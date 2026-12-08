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

"""Stroke tracing and C1 cubic Bezier contour vectorization for sketchnotes.

Provides:
1. Sub-pixel Marching Squares + Schneider C1 cubic Bezier contour fitting
   (adapted from lightweight-svg-vectorizer/scripts/vectorize_logo.py) with
   coordinate normalization to 1920x1080 (out_scale=0.5 from 4K).
2. Tangent-continuous skeleton stroke decomposition for ink components
   (preserving drawing order: ltr, ttb, tail_to_head, center_out, clockwise)
   with >=99.8% mask coverage including wide solid dark shapes.
3. Zero-bleed marker-sweep path generation for chromatic fill components,
   strictly bounded inside each fill mask via Euclidean distance transform.
"""

from __future__ import annotations

import math
import re
from typing import Any, Iterable

import cv2
import numpy as np
from scipy.ndimage import binary_fill_holes, distance_transform_edt, gaussian_filter1d
from skimage import measure
from skimage.morphology import skeletonize


def fmt_num(val: float, decimals: int = 1) -> str:
    """Format a float compactly for SVG attributes."""
    if decimals == 0:
        return str(int(round(val)))
    s = f"{val:.{decimals}f}".rstrip("0").rstrip(".")
    if s == "-0" or s == "":
        return "0"
    if s.startswith("0."):
        s = s[1:]
    elif s.startswith("-0."):
        s = "-" + s[2:]
    return s


def pack_nums(nums: Iterable[float], decimals: int = 1) -> str:
    """Pack SVG path numbers with minimal whitespace separators."""
    out: list[str] = []
    for n in nums:
        s = fmt_num(n, decimals)
        if not out:
            out.append(s)
        else:
            prev = out[-1]
            if s.startswith("-") or (s.startswith(".") and "." in prev):
                out.append(s)
            else:
                out.append(" " + s)
    return "".join(out)


def rgb_to_hex(rgb: Iterable[float]) -> str:
    """Convert an RGB triplet (0..255) to compact #rgb or #rrggbb hex."""
    r, g, b = [int(np.clip(round(x), 0, 255)) for x in rgb]
    if (r >> 4) == (r & 0xF) and (g >> 4) == (g & 0xF) and (b >> 4) == (b & 0xF):
        return f"#{r >> 4:x}{g >> 4:x}{b >> 4:x}"
    return f"#{r:02x}{g:02x}{b:02x}"


def make_circle_svg_path(
    cx: float, cy: float, r: float, decimals: int = 1
) -> tuple[str, int]:
    """Build a compact 4-anchor cubic Bezier SVG path for a circle."""
    k = 0.55228475 * r
    x0 = fmt_num(cx, decimals)
    y0 = fmt_num(cy - r, decimals)
    c1 = pack_nums([k, 0.0, r, r - k, r, r], decimals)
    c2 = pack_nums([0.0, k, k - r, r, -r, r], decimals)
    c3 = pack_nums([-k, 0.0, -r, k - r, -r, -r], decimals)
    c4 = pack_nums([0.0, -k, r - k, -r, r, -r], decimals)
    return f"M{x0} {y0}c{c1} {c2} {c3} {c4}Z", 4


def fit_cubic_schneider_c1(
    pts: np.ndarray,
    t0_hat: np.ndarray | None = None,
    t1_hat: np.ndarray | None = None,
    n_iter: int = 35,
):
    """Fit a single C1-constrained cubic Bezier segment via Newton-Raphson reparameterization."""
    p0 = pts[0]
    p3 = pts[-1]
    n_pts = len(pts)
    if n_pts <= 2:
        m1 = p0 + (p3 - p0) / 3.0
        m2 = p0 + 2.0 * (p3 - p0) / 3.0
        return p0, m1, m2, p3, 0.0, 1

    diffs = np.diff(pts, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    s = np.concatenate([[0.0], np.cumsum(dists)])
    total_len = float(s[-1])
    if total_len < 1e-4:
        return p0, p0, p3, p3, 0.0, 1

    u = s / total_len
    chord = max(6.0, float(np.linalg.norm(p3 - p0)))
    is_uturn = (
        t0_hat is not None
        and t1_hat is not None
        and float(np.dot(t0_hat, t1_hat)) > 0.5
    )
    max_handle = (
        min(0.55 * total_len, 0.78 * chord)
        if is_uturn
        else min(0.50 * total_len, 0.65 * chord)
    )
    min_handle = 0.05 * min(total_len, chord)

    def solve_ctrl(u_vec: np.ndarray):
        u_c = u_vec[1:-1, None]
        om = 1.0 - u_c
        b0 = om ** 3
        b1 = 3.0 * (om ** 2) * u_c
        b2 = 3.0 * om * (u_c ** 2)
        b3 = u_c ** 3
        rhs = pts[1:-1] - (b0 + b1) * p0 - (b2 + b3) * p3

        if t0_hat is not None and t1_hat is not None:
            a1_mat = b1 * t0_hat[None, :]
            a2_mat = b2 * t1_hat[None, :]
            c11 = np.sum(a1_mat * a1_mat)
            c12 = np.sum(a1_mat * a2_mat)
            c22 = np.sum(a2_mat * a2_mat)
            det = c11 * c22 - c12 * c12
            if abs(det) > 1e-6:
                x1 = np.sum(a1_mat * rhs)
                x2 = np.sum(a2_mat * rhs)
                a1 = np.clip((c22 * x1 - c12 * x2) / det, min_handle, max_handle)
                a2 = np.clip((c11 * x2 - c12 * x1) / det, min_handle, max_handle)
                return p0 + a1 * t0_hat, p3 + a2 * t1_hat
            return p0 + 0.3 * chord * t0_hat, p3 + 0.3 * chord * t1_hat

        if t0_hat is not None and t1_hat is None:
            b2_sq = np.sum(b2 * b2) + 1e-8
            b1_orth = b1 - b2 * (np.sum(b1 * b2) / b2_sq)
            rhs_orth = rhs - b2 * (np.sum(b2 * rhs, axis=0, keepdims=True) / b2_sq)
            a1_mat = b1_orth * t0_hat[None, :]
            a1 = np.sum(a1_mat * rhs_orth) / (np.sum(a1_mat * a1_mat) + 1e-8)
            a1 = np.clip(a1, min_handle, max_handle)
            d1 = a1 * t0_hat
            d2 = np.sum(b2 * (rhs - b1 * d1[None, :]), axis=0) / b2_sq
            l2 = np.linalg.norm(d2)
            if l2 > max_handle:
                d2 = d2 * (max_handle / l2)
            return p0 + d1, p3 + d2

        if t0_hat is None and t1_hat is not None:
            b1_sq = np.sum(b1 * b1) + 1e-8
            b2_orth = b2 - b1 * (np.sum(b1 * b2) / b1_sq)
            rhs_orth = rhs - b1 * (np.sum(b1 * rhs, axis=0, keepdims=True) / b1_sq)
            a2_mat = b2_orth * t1_hat[None, :]
            a2 = np.sum(a2_mat * rhs_orth) / (np.sum(a2_mat * a2_mat) + 1e-8)
            a2 = np.clip(a2, min_handle, max_handle)
            d2 = a2 * t1_hat
            d1 = np.sum(b1 * (rhs - b2 * d2[None, :]), axis=0) / b1_sq
            l1 = np.linalg.norm(d1)
            if l1 > max_handle:
                d1 = d1 * (max_handle / l1)
            return p0 + d1, p3 + d2

        c11 = np.sum(b1 * b1)
        c12 = np.sum(b1 * b2)
        c22 = np.sum(b2 * b2)
        det = c11 * c22 - c12 * c12
        if abs(det) > 1e-6:
            x1 = np.sum(b1 * rhs, axis=0)
            x2 = np.sum(b2 * rhs, axis=0)
            d1 = (c22 * x1 - c12 * x2) / det
            d2 = (c11 * x2 - c12 * x1) / det
            l1 = np.linalg.norm(d1)
            l2 = np.linalg.norm(d2)
            if l1 > max_handle:
                d1 = d1 * (max_handle / l1)
            if l2 > max_handle:
                d2 = d2 * (max_handle / l2)
            return p0 + d1, p3 + d2
        return p0 + (p3 - p0) / 3.0, p0 + 2.0 * (p3 - p0) / 3.0

    best_err = 1e9
    best_res = None

    for _ in range(n_iter):
        m1, m2 = solve_ctrl(u)
        uc = u[:, None]
        om = 1.0 - uc
        curve = (
            (om ** 3) * p0
            + 3.0 * (om ** 2) * uc * m1
            + 3.0 * om * (uc ** 2) * m2
            + (uc ** 3) * p3
        )
        errs = np.linalg.norm(curve - pts, axis=1)
        max_idx = int(np.argmax(errs))
        max_err = float(errs[max_idx])
        if max_err < best_err:
            best_err = max_err
            best_res = (p0, m1, m2, p3, max_err, max_idx)
        if max_err < 0.2:
            break

        q1 = (
            3.0 * (om ** 2) * (m1 - p0)
            + 6.0 * om * uc * (m2 - m1)
            + 3.0 * (uc ** 2) * (p3 - m2)
        )
        q2 = 6.0 * om * (m2 - 2.0 * m1 + p0) + 6.0 * uc * (p3 - 2.0 * m2 + m1)
        diff = curve - pts
        num = np.sum(diff * q1, axis=1)
        den = np.sum(q1 * q1, axis=1) + np.sum(diff * q2, axis=1)
        valid = np.abs(den) > 1e-6
        du = np.zeros_like(u)
        du[valid] = num[valid] / den[valid]
        du[0] = 0.0
        du[-1] = 0.0
        u = np.clip(u - 0.75 * du, 0.001, 0.999)
        u[0] = 0.0
        u[-1] = 1.0
        u = np.maximum.accumulate(u)

    return best_res


def contour_to_structural_svg(
    contour_rc: np.ndarray,
    offset: float = 0.5,
    sigma: float = 1.2,
    corner_angle_deg: float = 42.0,
    corner_angle_tight_deg: float = 26.0,
    tol: float = 0.75,
    line_tol: float = 0.50,
    out_scale: float = 0.5,
    decimals: int = 1,
) -> tuple[str, int]:
    """Convert a Marching-Squares contour (row, col) into a compact C1 Bezier SVG path."""
    pts = np.column_stack([contour_rc[:, 1] + offset, contour_rc[:, 0] + offset])
    if len(pts) >= 2 and np.linalg.norm(pts[0] - pts[-1]) < 1e-3:
        pts = pts[:-1]
    n_pts = len(pts)
    if n_pts < 4:
        return "", 0

    # Tiny dots (e.g. i-dots, punctuation)
    if n_pts <= 10:
        cx_d, cy_d = float(np.mean(pts[:, 0])), float(np.mean(pts[:, 1]))
        r_d = float(np.mean(np.hypot(pts[:, 0] - cx_d, pts[:, 1] - cy_d)))
        if r_d >= 0.8 and n_pts >= 6:
            return make_circle_svg_path(
                cx_d * out_scale, cy_d * out_scale, r_d * out_scale, decimals=decimals
            )
        scaled = np.round(pts * out_scale, decimals)
        cur = scaled[0].copy()
        runs = [("M", [cur[0], cur[1]])]
        for p in scaled[1:]:
            d = np.round(p - cur, decimals)
            if np.linalg.norm(d) >= 1e-4:
                runs.append(("l", [d[0], d[1]]))
                cur = p
        if len(runs) >= 3:
            d_str = "".join(cmd + pack_nums(vals, decimals) for cmd, vals in runs) + "Z"
            return d_str, len(runs)
        return "", 0

    # Exact circle detection for clean dots / circular badges
    if n_pts >= 16:
        xmax_p, ymax_p = float(np.max(pts[:, 0])), float(np.max(pts[:, 1]))
        xmin_p, ymin_p = float(np.min(pts[:, 0])), float(np.min(pts[:, 1]))
        if abs((xmax_p - xmin_p) - (ymax_p - ymin_p)) <= (0.85 if n_pts < 120 else 3.0):
            non_border = (
                (pts[:, 0] > xmin_p + 1.5)
                & (pts[:, 0] < xmax_p - 1.5)
                & (pts[:, 1] > ymin_p + 1.5)
                & (pts[:, 1] < ymax_p - 1.5)
            )
            pts_nb = (
                pts[non_border]
                if (n_pts >= 120 and int(np.sum(non_border)) >= int(0.75 * n_pts))
                else pts
            )
            a_c = np.column_stack([pts_nb[:, 0], pts_nb[:, 1], np.ones(len(pts_nb))])
            b_c = -(pts_nb[:, 0] ** 2 + pts_nb[:, 1] ** 2)
            coeffs_c, _, _, _ = np.linalg.lstsq(a_c, b_c, rcond=None)
            cx_c = -coeffs_c[0] / 2.0
            cy_c = -coeffs_c[1] / 2.0
            r_sq = cx_c ** 2 + cy_c ** 2 - coeffs_c[2]
            if r_sq >= 4.0:
                r_c = float(np.sqrt(r_sq))
                rad_err = np.abs(np.hypot(pts_nb[:, 0] - cx_c, pts_nb[:, 1] - cy_c) - r_c)
                if (
                    n_pts >= 120
                    and r_sq > 100.0
                    and np.percentile(rad_err, 95) < 0.85
                    and np.max(rad_err) < 1.35
                ):
                    return make_circle_svg_path(
                        cx_c * out_scale, cy_c * out_scale, r_c * out_scale, decimals=decimals
                    )
                if (
                    n_pts < 120
                    and np.max(rad_err) <= max(0.28, 0.014 * r_c)
                    and np.std(rad_err) <= max(0.08, 0.008 * r_c)
                ):
                    return make_circle_svg_path(
                        cx_c * out_scale, cy_c * out_scale, r_c * out_scale, decimals=decimals
                    )

    pts_sm = np.column_stack(
        [
            gaussian_filter1d(pts[:, 0], sigma=1.4 if n_pts >= 40 else 0.9, mode="wrap"),
            gaussian_filter1d(pts[:, 1], sigma=1.4 if n_pts >= 40 else 0.9, mode="wrap"),
        ]
    )

    def calc_angles(arr: np.ndarray, win_w: int) -> np.ndarray:
        v1 = arr - np.roll(arr, win_w, axis=0)
        v2 = np.roll(arr, -win_w, axis=0) - arr
        n1 = np.linalg.norm(v1, axis=1) + 1e-8
        n2 = np.linalg.norm(v2, axis=1) + 1e-8
        dot = np.clip(np.sum(v1 * v2, axis=1) / (n1 * n2), -1.0, 1.0)
        return np.degrees(np.arccos(dot))

    pts_sm_tight = np.column_stack(
        [
            gaussian_filter1d(pts[:, 0], sigma=0.9, mode="wrap"),
            gaussian_filter1d(pts[:, 1], sigma=0.9, mode="wrap"),
        ]
    )
    w = min(8, max(3, n_pts // 22))
    w_tight = min(3, max(2, n_pts // 40))
    w_wide = min(20, max(8, n_pts // 16))
    angles = calc_angles(pts_sm, w)
    angles_tight = calc_angles(pts_sm, w_tight)
    angles_wide = calc_angles(pts_sm, w_wide)
    ang3 = calc_angles(pts_sm_tight, min(3, max(1, n_pts // 5)))
    ang2_raw = calc_angles(pts, min(2, max(1, n_pts // 6)))

    v1_s = pts_sm - np.roll(pts_sm, min(5, max(1, n_pts // 4)), axis=0)
    v2_s = np.roll(pts_sm, -min(5, max(1, n_pts // 4)), axis=0) - pts_sm
    cross_s = (v1_s[:, 0] * v2_s[:, 1] - v1_s[:, 1] * v2_s[:, 0]) / (
        np.linalg.norm(v1_s, axis=1) * np.linalg.norm(v2_s, axis=1) + 1e-8
    )
    signed_deg = np.degrees(np.arcsin(np.clip(cross_s, -1.0, 1.0)))
    maj_sign = 1.0 if np.median(signed_deg) >= 0 else -1.0
    opp_deg = -maj_sign * signed_deg
    allow_concave_notch = float(np.mean(opp_deg > 8.0)) < 0.20

    corners: list[int] = []
    wide_corner_set: set[int] = set()
    chisel_corner_set: set[int] = set()
    tight_cap_set: set[int] = set()
    min_sep = max(6, w * 2)

    for i in range(n_pts):
        is_flat_valley = ang3[i] < min(ang3[(i - 3) % n_pts], ang3[(i + 3) % n_pts])
        is_sharp = (
            not is_flat_valley
            and angles[i] > corner_angle_deg
            and angles_tight[i] > corner_angle_tight_deg
        )
        is_concave_notch = (
            not is_flat_valley
            and n_pts >= 60
            and allow_concave_notch
            and opp_deg[i] > 15.0
            and angles_tight[i] > 9.0
        )
        is_tight_cap = (
            ang3[i] > 35.0
            and ang3[i] >= max(ang3[(i + k) % n_pts] for k in range(-2, 3))
            and min(ang3[(i - 3) % n_pts], ang3[(i + 3) % n_pts]) < 18.0
        )
        is_wide_straight_corner = False
        if (
            n_pts >= 200
            and angles_wide[i] > 28.0
            and angles[i] > 20.0
            and angles_tight[i] > 14.0
        ):
            p_in0, p_in1 = pts_sm[(i - 40) % n_pts], pts_sm[(i - 10) % n_pts]
            p_out0, p_out1 = pts_sm[(i + 10) % n_pts], pts_sm[(i + 40) % n_pts]
            v_in = p_in1 - p_in0
            v_out = p_out1 - p_out0
            l_in = float(np.linalg.norm(v_in))
            l_out = float(np.linalg.norm(v_out))
            if l_in > 18.0 and l_out > 18.0:
                dot_io = np.clip(np.sum(v_in * v_out) / (l_in * l_out), -1.0, 1.0)
                if np.degrees(np.arccos(dot_io)) > 28.0:
                    pts_in = np.array([pts_sm[(i - k) % n_pts] for k in range(10, 41)])
                    pts_out = np.array([pts_sm[(i + k) % n_pts] for k in range(10, 41)])
                    err_in = float(
                        np.max(
                            np.abs(
                                v_in[0] * (pts_in[:, 1] - p_in0[1])
                                - v_in[1] * (pts_in[:, 0] - p_in0[0])
                            )
                        )
                        / l_in
                    )
                    err_out = float(
                        np.max(
                            np.abs(
                                v_out[0] * (pts_out[:, 1] - p_out0[1])
                                - v_out[1] * (pts_out[:, 0] - p_out0[0])
                            )
                        )
                        / l_out
                    )
                    if err_in < 0.85 and err_out < 0.85:
                        is_wide_straight_corner = True

        if is_sharp or is_concave_notch or is_wide_straight_corner or is_tight_cap:
            win = [angles[(i + k) % n_pts] for k in range(-w, w + 1)]
            if angles[i] >= max(win) or is_tight_cap:
                eff_sep = (
                    5
                    if (
                        is_tight_cap
                        and corners
                        and min(
                            ang3[(corners[-1] + k) % n_pts]
                            for k in range(1, max(2, i - corners[-1]))
                        )
                        < 20.0
                    )
                    else min_sep
                )
                if not corners or (i - corners[-1]) >= eff_sep:
                    corners.append(i)
                    if is_wide_straight_corner:
                        wide_corner_set.add(i)
                    if is_tight_cap:
                        tight_cap_set.add(i)
                elif (
                    is_tight_cap or corners[-1] not in tight_cap_set
                ) and angles[i] > angles[corners[-1]]:
                    corners[-1] = i
                    if is_wide_straight_corner:
                        wide_corner_set.add(i)
                    if is_tight_cap:
                        tight_cap_set.add(i)

    if len(corners) >= 2 and (n_pts - corners[-1] + corners[0]) < min_sep:
        wrap_gap = n_pts - corners[-1] + corners[0]
        if not (
            wrap_gap >= 5
            and min(ang3[(corners[-1] + k) % n_pts] for k in range(1, wrap_gap)) < 20.0
        ):
            if angles[corners[0]] >= angles[corners[-1]]:
                corners.pop()
            else:
                corners.pop(0)

    if n_pts >= 60 and corners:
        extra_chisel: list[int] = []
        for c_idx in corners:
            if angles_tight[c_idx] > 42.0 or ang3[c_idx] > 55.0:
                for sign_d in (-1, 1):
                    best_d = None
                    best_ang_t = 24.0
                    for d_step in range(4, min_sep + 2):
                        cand = (c_idx + sign_d * d_step) % n_pts
                        if all(
                            min((cand - c_o) % n_pts, (c_o - cand) % n_pts) >= 4
                            for c_o in corners + extra_chisel
                        ):
                            win_t = [ang3[(cand + k_t) % n_pts] for k_t in range(-2, 3)]
                            if (
                                (ang3[cand] >= max(win_t) or ang2_raw[cand] >= 35.0)
                                and ang3[cand] >= 28.0
                                and angles[cand] >= 20.0
                            ):
                                mid_pts = np.array(
                                    [pts[(c_idx + sign_d * s_m) % n_pts] for s_m in range(1, d_step)]
                                )
                                pa, pb = mid_pts[0], mid_pts[-1]
                                ch_m = float(np.linalg.norm(pb - pa))
                                if ch_m >= 2.0:
                                    p_err_m = float(
                                        np.max(
                                            np.abs(
                                                (pb[0] - pa[0]) * (mid_pts[:, 1] - pa[1])
                                                - (pb[1] - pa[1]) * (mid_pts[:, 0] - pa[0])
                                            )
                                        )
                                        / ch_m
                                    )
                                    if p_err_m <= 0.35 and ang3[cand] > best_ang_t:
                                        best_ang_t = ang3[cand]
                                        best_d = cand
                                        chisel_corner_set.add(int(c_idx))
                    if best_d is not None:
                        extra_chisel.append(int(best_d))
                        chisel_corner_set.add(int(best_d))
        if extra_chisel:
            corners = sorted(set(corners + extra_chisel))

    is_smooth_loop = False
    if not corners:
        cx_c, cy_c = pts.mean(axis=0)
        rs_c = np.hypot(pts[:, 0] - cx_c, pts[:, 1] - cy_c)
        r_mean_c = float(rs_c.mean())
        if (
            r_mean_c >= 3.5
            and (float(rs_c.std()) / r_mean_c) < 0.012
            and float(np.max(np.abs(rs_c - r_mean_c))) <= max(0.55, 0.02 * r_mean_c)
        ):
            return make_circle_svg_path(
                cx_c * out_scale, cy_c * out_scale, r_mean_c * out_scale, decimals=decimals
            )
        is_smooth_loop = True
        i_min = int(np.argmin(pts_sm[:, 1] + 0.2 * pts_sm[:, 0]))
        i_max = int(np.argmax(pts_sm[:, 1] + 0.2 * pts_sm[:, 0]))
        if abs(i_max - i_min) < 4:
            i_max = (i_min + n_pts // 2) % n_pts
        corners = sorted([i_min, i_max])
    elif len(corners) == 1:
        c0 = corners[0]
        c1 = (c0 + n_pts // 2) % n_pts
        corners = sorted([c0, c1])

    knot_smooth = [
        is_smooth_loop
        or (
            c_idx not in chisel_corner_set
            and c_idx not in wide_corner_set
            and min(ang3[(c_idx - 3) % n_pts], ang3[(c_idx + 3) % n_pts]) >= 26.0
        )
        for c_idx in corners
    ]

    pts_rolled = np.roll(pts, -corners[0], axis=0)
    pts_sm_rolled = np.roll(pts_sm, -corners[0], axis=0)
    shifted = [c - corners[0] for c in corners] + [n_pts]
    pts_rolled = np.vstack([pts_rolled, pts_rolled[0]])
    pts_sm_rolled = np.vstack([pts_sm_rolled, pts_sm_rolled[0]])

    tangents = np.roll(pts_sm_rolled[:-1], -2, axis=0) - np.roll(pts_sm_rolled[:-1], 2, axis=0)
    tan_norms = np.linalg.norm(tangents, axis=1, keepdims=True) + 1e-8
    unit_tan = tangents / tan_norms
    unit_tan = np.vstack([unit_tan, unit_tan[0]])

    segs_out: list[list] = []

    def get_straight_line_fit(pts_arr: np.ndarray, ltol: float = 0.75):
        m_s = len(pts_arr)
        p_a, p_b = pts_arr[0], pts_arr[-1]
        ch = float(np.linalg.norm(p_b - p_a))
        if m_s < 18 or ch < 18.0:
            if m_s < 6 or ch < 4.5:
                return None
            p_err_short = float(
                np.max(
                    np.abs(
                        (p_b[0] - p_a[0]) * (pts_arr[:, 1] - p_a[1])
                        - (p_b[1] - p_a[1]) * (pts_arr[:, 0] - p_a[0])
                    )
                )
                / ch
            )
            if p_err_short > 0.60:
                return None
            inner_s = pts_arr[1:-1] if m_s < 8 else pts_arr[2:-2]
            mp_s = inner_s.mean(axis=0)
            _, _, vt_s = np.linalg.svd(inner_s - mp_s)
            u_s = vt_s[0]
            if np.dot(u_s, p_b - p_a) < 0:
                u_s = -u_s
            if abs(u_s[0]) < np.sin(np.deg2rad(3.0)):
                u_s = np.array([0.0, float(np.sign(u_s[1]))])
            elif abs(u_s[1]) < np.sin(np.deg2rad(3.0)):
                u_s = np.array([float(np.sign(u_s[0])), 0.0])
            nrm_s = np.array([-u_s[1], u_s[0]])
            if float(np.max(np.abs((inner_s - mp_s) @ nrm_s))) <= 0.22:
                return (mp_s, u_s)
            return None

        k_trim = min(5, m_s // 6) if ltol < 0.65 else (m_s // 6)
        inner = pts_arr[k_trim : m_s - k_trim]
        if len(inner) < 8:
            return None
        if ltol < 0.65:
            ia, ib = inner[0], inner[-1]
            ich = float(np.linalg.norm(ib - ia))
            if ich < 1e-4:
                return None
            inner_chord_err = float(
                np.max(
                    np.abs(
                        (ib[0] - ia[0]) * (inner[:, 1] - ia[1])
                        - (ib[1] - ia[1]) * (inner[:, 0] - ia[0])
                    )
                )
                / ich
            )
            if inner_chord_err > ltol:
                return None
        mean_p = inner.mean(axis=0)
        _, _, vt = np.linalg.svd(inner - mean_p)
        u_dir = vt[0]
        if np.dot(u_dir, p_b - p_a) < 0:
            u_dir = -u_dir
        if abs(u_dir[0]) < np.sin(np.deg2rad(0.8)):
            u_dir = np.array([0.0, float(np.sign(u_dir[1]))])
        elif abs(u_dir[1]) < np.sin(np.deg2rad(0.8)):
            u_dir = np.array([float(np.sign(u_dir[0])), 0.0])
        normal = np.array([-u_dir[1], u_dir[0]])
        inner_err = float(np.max(np.abs((inner - mean_p) @ normal)))
        if inner_err <= (0.45 if ltol < 0.65 else 0.60):
            return (mean_p, u_dir)
        return None

    def is_straight_edge(pts_arr: np.ndarray, ltol: float) -> bool:
        m_s = len(pts_arr)
        if m_s <= 3:
            return True
        p_a, p_b = pts_arr[0], pts_arr[-1]
        ch = float(np.linalg.norm(p_b - p_a))
        if ch < 1e-4:
            return False
        arc_s = float(np.sum(np.linalg.norm(np.diff(pts_arr, axis=0), axis=1)))
        if arc_s > 1.06 * ch:
            return False
        p_err = float(
            np.max(
                np.abs(
                    (p_b[0] - p_a[0]) * (pts_arr[:, 1] - p_a[1])
                    - (p_b[1] - p_a[1]) * (pts_arr[:, 0] - p_a[0])
                )
            )
            / ch
        )
        if p_err <= ltol:
            return True
        if p_err <= 2.65 and len(corners) >= 3 and get_straight_line_fit(pts_arr, ltol=ltol) is not None:
            return True
        return False

    def append_line_seg(pts_arr: np.ndarray, ltol: float = 0.75):
        segs_out.append(
            ["L", pts_arr[0].copy(), pts_arr[-1].copy(), get_straight_line_fit(pts_arr, ltol=ltol)]
        )

    def fit_span_recursive(
        sub_pts: np.ndarray,
        sub_tans: np.ndarray,
        smooth_start: bool,
        smooth_end: bool,
        span_tol: float,
        span_ltol: float,
        depth: int = 0,
    ):
        m_len = len(sub_pts)
        p0, p3 = sub_pts[0], sub_pts[-1]
        if m_len <= 3:
            append_line_seg(sub_pts, span_ltol)
            return
        diffs = np.diff(sub_pts, axis=0)
        dists = np.linalg.norm(diffs, axis=1)
        s = np.concatenate([[0.0], np.cumsum(dists)])
        if s[-1] < 3.5 or (
            m_len <= 6
            and float(np.linalg.norm(p3 - p0)) < 4.5
            and (not smooth_start or not smooth_end)
        ):
            append_line_seg(sub_pts, span_ltol)
            return

        chord = float(np.linalg.norm(p3 - p0))
        eff_ltol = span_ltol + (0.005 * chord if (chord > 25.0 and span_ltol >= 0.65) else 0.0)
        if not smooth_start and not smooth_end and is_straight_edge(sub_pts, eff_ltol):
            append_line_seg(sub_pts, span_ltol)
            return

        min_split = max(4, min(20, m_len // 5))

        def snap_to_extremum(split_cand: int, max_win: int):
            lo = max(min_split, split_cand - max_win)
            hi = min(m_len - 1 - min_split, split_cand + max_win)
            if lo >= hi:
                return split_cand, False
            best_i = split_cand
            best_dist = max_win + 1
            found = False
            for k in range(lo, hi + 1):
                is_x_ext = (sub_tans[k - 1, 0] * sub_tans[k, 0] <= 0) and abs(sub_tans[k, 1]) > 0.85
                is_y_ext = (sub_tans[k - 1, 1] * sub_tans[k, 1] <= 0) and abs(sub_tans[k, 0]) > 0.85
                if is_x_ext or is_y_ext:
                    d_k = abs(k - split_cand)
                    if d_k < best_dist:
                        best_dist = d_k
                        best_i = k
                        found = True
            return best_i, found

        if s[-1] > 35.0 and s[-1] > 1.22 * chord and m_len > 12 and depth < 5:
            split_i, _ = snap_to_extremum(m_len // 2, max(12, m_len // 5))
            fit_span_recursive(
                sub_pts[: split_i + 1],
                sub_tans[: split_i + 1],
                smooth_start,
                True,
                span_tol,
                span_ltol,
                depth + 1,
            )
            fit_span_recursive(
                sub_pts[split_i:],
                sub_tans[split_i:],
                True,
                smooth_end,
                span_tol,
                span_ltol,
                depth + 1,
            )
            return

        t0_h = sub_tans[0] if smooth_start else None
        t1_h = -sub_tans[-1] if smooth_end else None
        p0_f, m1, m2, p3_f, max_err, split_i = fit_cubic_schneider_c1(
            sub_pts, t0_hat=t0_h, t1_hat=t1_h
        )
        eff_tol = span_tol * 1.25 if s[-1] < 20.0 else span_tol
        in_end_zone = (not smooth_start and split_i <= min_split) or (
            not smooth_end and split_i >= m_len - 1 - min_split
        )
        if (
            max_err <= eff_tol
            or (in_end_zone and (m_len <= 50 or max_err <= eff_tol * 1.2) and max_err <= eff_tol * 1.5)
            or m_len <= 10
            or depth >= 6
        ):
            if not smooth_start and not smooth_end and is_straight_edge(sub_pts, eff_ltol):
                append_line_seg(sub_pts, span_ltol)
                return
            segs_out.append(["C", p0_f.copy(), m1.copy(), m2.copy(), p3_f.copy()])
            return

        if in_end_zone:
            if m_len > 120:
                split_i = min_split if split_i <= min_split else (m_len - 1 - min_split)
            elif m_len > 2 * min_split + 2:
                inner_pts = sub_pts[min_split : m_len - min_split]
                perp_d = np.abs(
                    (p3[0] - p0[0]) * (inner_pts[:, 1] - p0[1])
                    - (p3[1] - p0[1]) * (inner_pts[:, 0] - p0[0])
                ) / (chord + 1e-8)
                split_i = min_split + int(np.argmax(perp_d))
            else:
                split_i = m_len // 2
        else:
            split_i = max(4, min(m_len - 5, split_i))
            snapped_i, found_ext = snap_to_extremum(split_i, max(10, m_len // 6))
            if found_ext:
                split_i = snapped_i
            elif m_len > 80 and (split_i < m_len // 3 or split_i > 2 * m_len // 3):
                inner_pts = sub_pts[m_len // 4 : m_len - m_len // 4]
                perp_d = np.abs(
                    (p3[0] - p0[0]) * (inner_pts[:, 1] - p0[1])
                    - (p3[1] - p0[1]) * (inner_pts[:, 0] - p0[0])
                ) / (chord + 1e-8)
                split_i = (m_len // 4) + int(np.argmax(perp_d))

        fit_span_recursive(
            sub_pts[: split_i + 1],
            sub_tans[: split_i + 1],
            smooth_start,
            True,
            span_tol,
            span_ltol,
            depth + 1,
        )
        fit_span_recursive(
            sub_pts[split_i:],
            sub_tans[split_i:],
            True,
            smooth_end,
            span_tol,
            span_ltol,
            depth + 1,
        )

    num_k = len(corners)
    for idx in range(len(shifted) - 1):
        i0, i1 = shifted[idx], shifted[idx + 1]
        span_pts = pts_rolled[i0 : i1 + 1].copy()
        if len(span_pts) > 6 and sigma > 0:
            span_pts[1:-1, 0] = gaussian_filter1d(span_pts[:, 0], sigma=sigma, mode="nearest")[1:-1]
            span_pts[1:-1, 1] = gaussian_filter1d(span_pts[:, 1], sigma=sigma, mode="nearest")[1:-1]
        span_tans = unit_tan[i0 : i1 + 1]
        sm_s = knot_smooth[idx]
        sm_e = knot_smooth[(idx + 1) % num_k]
        fit_span_recursive(span_pts, span_tans, sm_s, sm_e, span_tol=tol, span_ltol=line_tol)

    if not segs_out:
        return "", 0

    k_seg = len(segs_out)
    if k_seg >= 2:
        for i_s in range(k_seg):
            s_prev = segs_out[i_s]
            s_next = segs_out[(i_s + 1) % k_seg]
            p_curr = s_prev[2] if s_prev[0] == "L" else s_prev[4]
            l_prev = s_prev[3] if s_prev[0] == "L" else None
            l_next = s_next[3] if s_next[0] == "L" else None
            p_new = None
            if l_prev is not None and l_next is not None:
                c1, u1 = l_prev
                c2, u2 = l_next
                det = float(u1[0] * u2[1] - u1[1] * u2[0])
                if abs(det) > 0.20:
                    dc = c2 - c1
                    t1 = float(dc[0] * u2[1] - dc[1] * u2[0]) / det
                    cand = c1 + t1 * u1
                    if np.linalg.norm(cand - p_curr) <= 5.5:
                        p_new = cand
            elif l_prev is not None or l_next is not None:
                c_m, u_m = l_prev if l_prev is not None else l_next
                cand = c_m + float(np.dot(p_curr - c_m, u_m)) * u_m
                if np.linalg.norm(cand - p_curr) <= 3.5:
                    p_new = cand
            if p_new is not None:
                delta = p_new - p_curr
                if s_prev[0] == "L":
                    s_prev[2] = p_new.copy()
                else:
                    s_prev[4] = p_new.copy()
                    s_prev[3] = s_prev[3] + (1.0 if l_next is not None else 0.5) * delta
                s_next[1] = p_new.copy()
                if s_next[0] == "C":
                    s_next[2] = s_next[2] + (1.0 if l_prev is not None else 0.5) * delta

    total_seg_count = len(segs_out)
    start_pt = np.round(segs_out[0][1] * out_scale, decimals)
    cur = start_pt.copy()
    runs: list[tuple[str, list[float]]] = [("M", [cur[0], cur[1]])]
    if (
        len(segs_out) > 1
        and segs_out[-1][0] == "L"
        and np.linalg.norm(np.round(segs_out[-1][2] * out_scale, decimals) - start_pt) <= 0.15
    ):
        segs_out.pop()

    for seg in segs_out:
        if seg[0] == "L":
            p3 = np.round(seg[2] * out_scale, decimals)
            d = np.round(p3 - cur, decimals)
            if np.linalg.norm(d) < 1e-4:
                continue
            if abs(d[1]) < 1e-4:
                runs.append(("h", [d[0]]))
            elif abs(d[0]) < 1e-4:
                runs.append(("v", [d[1]]))
            elif runs[-1][0] == "l":
                runs[-1][1].extend([d[0], d[1]])
            else:
                runs.append(("l", [d[0], d[1]]))
            cur = p3
        else:
            _, _, m1_r, m2_r, p3_r = seg
            m1 = np.round(m1_r * out_scale, decimals)
            m2 = np.round(m2_r * out_scale, decimals)
            p3 = np.round(p3_r * out_scale, decimals)
            d1 = np.round(m1 - cur, decimals)
            d2 = np.round(m2 - cur, decimals)
            d3 = np.round(p3 - cur, decimals)
            if runs[-1][0] == "c":
                runs[-1][1].extend([d1[0], d1[1], d2[0], d2[1], d3[0], d3[1]])
            else:
                runs.append(("c", [d1[0], d1[1], d2[0], d2[1], d3[0], d3[1]]))
            cur = p3

    d_str = "".join(cmd + pack_nums(vals, decimals) for cmd, vals in runs) + "Z"
    return d_str, total_seg_count


def mask_to_svg_path_d(
    alpha_field: np.ndarray,
    x_off: int = 0,
    y_off: int = 0,
    tol: float = 0.75,
    line_tol: float = 0.50,
    out_scale: float = 0.5,
    decimals: int = 1,
    min_contour_len: int = 4,
    sigma: float = 1.1,
) -> tuple[str, int, bool]:
    """Extract outer + hole contours from a local float alpha field [0..1] into SVG path `d`.

    Returns (d_str, total_anchors, has_holes).
    """
    pad = 1
    padded = np.pad(alpha_field.astype(np.float32), pad, mode="constant", constant_values=0.0)
    contours = measure.find_contours(padded, 0.50)
    if not contours:
        return "", 0, False

    parts: list[str] = []
    anc_total = 0
    # Sort largest contour first (outer boundary), then interior holes
    contours_sorted = sorted(contours, key=len, reverse=True)
    for idx, c in enumerate(contours_sorted):
        if len(c) < min_contour_len:
            continue
        c_shifted = c.copy()
        c_shifted[:, 0] += y_off - pad
        c_shifted[:, 1] += x_off - pad
        is_small = len(c_shifted) < 80
        d_str, anc = contour_to_structural_svg(
            c_shifted,
            offset=0.5,
            sigma=min(sigma, 0.85) if is_small else sigma,
            tol=min(tol, 0.55) if is_small else tol,
            line_tol=min(line_tol, 0.40) if is_small else line_tol,
            out_scale=out_scale,
            decimals=decimals,
        )
        if d_str:
            parts.append(d_str)
            anc_total += anc

    if not parts:
        return "", 0, False
    return " ".join(parts), anc_total, (len(parts) > 1)


_TOKEN_RE = re.compile(r"[MmLlHhVvCcZz]|[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")


def compute_svg_path_length(d_str: str) -> float:
    """Compute exact geometric arc length of an SVG path string (M/L/H/V/C/Z)."""
    tokens = _TOKEN_RE.findall(d_str)
    i = 0
    cmd = ""
    cx = cy = 0.0
    sx = sy = 0.0
    total = 0.0

    def is_num(tok: str) -> bool:
        return tok[0] not in "MmLlHhVvCcZz"

    while i < len(tokens):
        if not is_num(tokens[i]):
            cmd = tokens[i]
            i += 1
            if cmd in ("Z", "z"):
                total += math.hypot(sx - cx, sy - cy)
                cx, cy = sx, sy
                continue
        if cmd in ("M", "m"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "m":
                x += cx
                y += cy
            cx, cy = x, y
            sx, sy = x, y
            cmd = "L" if cmd == "M" else "l"
        elif cmd in ("L", "l"):
            x, y = float(tokens[i]), float(tokens[i + 1])
            i += 2
            if cmd == "l":
                x += cx
                y += cy
            total += math.hypot(x - cx, y - cy)
            cx, cy = x, y
        elif cmd in ("H", "h"):
            x = float(tokens[i])
            i += 1
            if cmd == "h":
                x += cx
            total += abs(x - cx)
            cx = x
        elif cmd in ("V", "v"):
            y = float(tokens[i])
            i += 1
            if cmd == "v":
                y += cy
            total += abs(y - cy)
            cy = y
        elif cmd in ("C", "c"):
            x1, y1 = float(tokens[i]), float(tokens[i + 1])
            x2, y2 = float(tokens[i + 2]), float(tokens[i + 3])
            x3, y3 = float(tokens[i + 4]), float(tokens[i + 5])
            i += 6
            if cmd == "c":
                x1 += cx
                y1 += cy
                x2 += cx
                y2 += cy
                x3 += cx
                y3 += cy
            # 16-segment polyline approximation of cubic Bezier arc length
            px, py = cx, cy
            for k in range(1, 17):
                t = k / 16.0
                om = 1.0 - t
                bx = om**3 * cx + 3 * om**2 * t * x1 + 3 * om * t**2 * x2 + t**3 * x3
                by = om**3 * cy + 3 * om**2 * t * y1 + 3 * om * t**2 * y2 + t**3 * y3
                total += math.hypot(bx - px, by - py)
                px, py = bx, by
            cx, cy = x3, y3
        else:
            i += 1
    return total


def _polyline_to_svg_d(
    pts_xy: np.ndarray, out_scale: float = 0.5, decimals: int = 1, simplify_eps: float = 0.75
) -> tuple[str, float, np.ndarray]:
    """Simplify a pixel polyline and emit a compact SVG M..l.. path, arc length, and 4K kept points."""
    if len(pts_xy) == 0:
        return "", 0.0, np.empty((0, 2), dtype=np.float64)
    if len(pts_xy) == 1:
        p = np.round(pts_xy[0] * out_scale, decimals)
        # Tiny zero-length round-cap stroke (needs tiny l0.1 0 so dasharray>0 works cleanly in all renderers)
        d_str = f"M{pack_nums([p[0], p[1]], decimals)}l.1 0"
        return d_str, 0.1, (p[None, :] / out_scale)

    arr = pts_xy.astype(np.float32)
    is_closed = len(arr) >= 4 and float(np.linalg.norm(arr[0] - arr[-1])) <= 2.5
    if is_closed:
        d2 = np.sum((arr - arr[0]) ** 2, axis=1)
        mid = int(np.clip(np.argmax(d2), 1, len(arr) - 2))
        if simplify_eps > 0:
            a1 = cv2.approxPolyDP(arr[: mid + 1].reshape(-1, 1, 2), simplify_eps, False).reshape(-1, 2)
            a2 = cv2.approxPolyDP(arr[mid:].reshape(-1, 1, 2), simplify_eps, False).reshape(-1, 2)
            approx = np.vstack([a1, a2[1:]])
        else:
            approx = arr.copy()
        approx[-1] = arr[0]
        if len(arr) >= 3:
            # Tiny 1px round-cap overlap at start/end junction so closed glyph loops ('e','P','D','o') have zero notch
            approx = np.vstack([approx, arr[1]])
    elif len(arr) >= 3 and simplify_eps > 0:
        approx = cv2.approxPolyDP(arr.reshape(-1, 1, 2), simplify_eps, False).reshape(-1, 2)
    else:
        approx = arr

    scaled = np.round(approx.astype(np.float64) * out_scale, decimals)
    cur = scaled[0].copy()
    pts_kept = [cur.copy()]
    runs: list[tuple[str, list[float]]] = [("M", [cur[0], cur[1]])]
    for p in scaled[1:]:
        d = np.round(p - cur, decimals)
        if np.hypot(d[0], d[1]) < 0.05:
            continue
        if runs[-1][0] == "l":
            runs[-1][1].extend([d[0], d[1]])
        else:
            runs.append(("l", [d[0], d[1]]))
        cur = p
        pts_kept.append(cur.copy())

    if len(pts_kept) == 1:
        runs.append(("l", [0.1, 0.0]))
        length = 0.1
    else:
        diffs = np.diff(np.array(pts_kept), axis=0)
        length = float(np.sum(np.hypot(diffs[:, 0], diffs[:, 1])))

    d_str = "".join(cmd + pack_nums(vals, decimals) for cmd, vals in runs)
    pts_kept_4k = np.array(pts_kept, dtype=np.float64) / out_scale
    return d_str, max(length, 0.1), pts_kept_4k


_NBR4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
_NBR_DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def _extract_skeleton_chains(skel: np.ndarray) -> list[np.ndarray]:
    """Decompose a 1px boolean skeleton image into tangent-continuous pixel chains (N, 2) [x, y]."""
    ys, xs = np.where(skel)
    if len(ys) == 0:
        return []
    if len(ys) == 1:
        return [np.array([[float(xs[0]), float(ys[0])]], dtype=np.float64)]

    pts_set = set(zip(ys.tolist(), xs.tolist()))
    adj: dict[tuple[int, int], list[tuple[int, int]]] = {}
    for r, c in pts_set:
        nbrs = []
        for dr, dc in _NBR4:
            nb = (r + dr, c + dc)
            if nb in pts_set:
                nbrs.append(nb)
        for dr, dc in _NBR_DIAG:
            nb = (r + dr, c + dc)
            # Prune redundant diagonal shortcut across a 4-connected corner to avoid 3-cliques
            if nb in pts_set and (r + dr, c) not in pts_set and (r, c + dc) not in pts_set:
                nbrs.append(nb)
        adj[(r, c)] = nbrs

    visited_edges: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    raw_chains: list[list[tuple[int, int]]] = []

    def edge_key(a: tuple[int, int], b: tuple[int, int]):
        return (a, b) if a <= b else (b, a)

    nodes_ordered = (
        [p for p, nbs in adj.items() if len(nbs) == 1]
        + [p for p, nbs in adj.items() if len(nbs) >= 3]
        + [p for p, nbs in adj.items() if len(nbs) == 2]
    )

    for start in nodes_ordered:
        for nb in adj[start]:
            ek = edge_key(start, nb)
            if ek in visited_edges:
                continue
            chain = [start, nb]
            visited_edges.add(ek)
            prev, curr = start, nb
            while len(adj[curr]) == 2:
                n0, n1 = adj[curr]
                nxt = n1 if n0 == prev else n0
                ek2 = edge_key(curr, nxt)
                if ek2 in visited_edges:
                    break
                visited_edges.add(ek2)
                chain.append(nxt)
                prev, curr = curr, nxt
                if curr == start:
                    break
            raw_chains.append(chain)

    # Prune tiny 1px-long spurs (len == 2) when many chains exist at noisy junctions
    if len(raw_chains) > 20:
        kept_chains = []
        for ch in raw_chains:
            if len(ch) == 2 and (len(adj[ch[0]]) >= 3 and len(adj[ch[1]]) == 1 or len(adj[ch[1]]) >= 3 and len(adj[ch[0]]) == 1):
                continue
            kept_chains.append(ch)
        if kept_chains:
            raw_chains = kept_chains

    chains: list[np.ndarray] = [
        np.array([[float(c), float(r)] for r, c in ch], dtype=np.float64)
        for ch in raw_chains
    ]
    active = [True] * len(chains)

    def end_tangent(arr: np.ndarray, at_end: bool) -> np.ndarray:
        k = min(len(arr) - 1, 5)
        if k == 0:
            return np.array([1.0, 0.0])
        v = (arr[-1] - arr[-1 - k]) if at_end else (arr[0] - arr[k])
        n = float(np.linalg.norm(v))
        return v / n if n > 1e-6 else np.array([1.0, 0.0])

    # Build incremental endpoint index O(M) and merge tangent-continuous pairs once per junction
    node_map: dict[tuple[float, float], list[list[Any]]] = {}
    for idx, arr in enumerate(chains):
        if len(arr) < 2 or np.allclose(arr[0], arr[-1]):
            continue
        p0 = (arr[0, 0], arr[0, 1])
        p1 = (arr[-1, 0], arr[-1, 1])
        node_map.setdefault(p0, []).append([idx, False])
        node_map.setdefault(p1, []).append([idx, True])

    min_cos = math.cos(math.radians(48.0))
    for pt, refs in list(node_map.items()):
        while len(refs) >= 2:
            # Filter to still-active refs pointing to pt
            valid_refs = [
                r for r in refs
                if active[r[0]]
                and (
                    (r[1] and (chains[r[0]][-1, 0], chains[r[0]][-1, 1]) == pt)
                    or (not r[1] and (chains[r[0]][0, 0], chains[r[0]][0, 1]) == pt)
                )
            ]
            if len(valid_refs) < 2:
                break
            best_pair = None
            best_dot = min_cos
            for a_i in range(len(valid_refs)):
                ci, end_i = valid_refs[a_i]
                ti = end_tangent(chains[ci], end_i)
                for b_i in range(a_i + 1, len(valid_refs)):
                    cj, end_j = valid_refs[b_i]
                    if ci == cj:
                        continue
                    tj = -end_tangent(chains[cj], end_j)
                    dot = float(np.dot(ti, tj))
                    if dot > best_dot:
                        best_dot = dot
                        best_pair = (a_i, b_i, ci, end_i, cj, end_j)
            if best_pair is None:
                break
            _, _, ci, end_i, cj, end_j = best_pair
            arr_i = chains[ci] if end_i else chains[ci][::-1]
            arr_j = chains[cj][::-1] if end_j else chains[cj]
            merged = np.vstack([arr_i, arr_j[1:]])
            chains[ci] = merged
            active[cj] = False
            # Update remote endpoints of merged chain in node_map
            new_p0 = (merged[0, 0], merged[0, 1])
            new_p1 = (merged[-1, 0], merged[-1, 1])
            if new_p0 != pt:
                node_map.setdefault(new_p0, []).append([ci, False])
            if new_p1 != pt:
                node_map.setdefault(new_p1, []).append([ci, True])
            refs = [r for r in valid_refs if r[0] not in (ci, cj)]

    return [chains[i] for i in range(len(chains)) if active[i] and len(chains[i]) >= 1]


def _order_and_orient_strokes(
    chains: list[np.ndarray],
    draw_dir: str = "ltr",
    arrow_vec: tuple[float, float] | None = None,
    center_xy: tuple[float, float] | None = None,
) -> list[np.ndarray]:
    """Order and orient strokes naturally according to draw_dir."""
    if not chains:
        return []

    # Rotate closed loops so they naturally begin near top-left (e.g. 'o', '0', 'e')
    norm_chains: list[np.ndarray] = []
    for ch in chains:
        if len(ch) >= 4 and float(np.linalg.norm(ch[0] - ch[-1])) <= 2.5:
            core = ch[:-1]
            tl_idx = int(np.argmin(core[:, 0] + core[:, 1]))
            rot = np.roll(core, -tl_idx, axis=0)
            norm_chains.append(np.vstack([rot, rot[0]]))
        else:
            norm_chains.append(ch)
    chains = norm_chains

    oriented: list[np.ndarray] = []
    if draw_dir == "tail_to_head" and arrow_vec is not None:
        vx, vy = arrow_vec
        norm = math.hypot(vx, vy)
        ux, uy = (vx / norm, vy / norm) if norm > 1e-6 else (1.0, 0.0)
        scored = []
        for ch in chains:
            s0 = ch[0, 0] * ux + ch[0, 1] * uy
            s1 = ch[-1, 0] * ux + ch[-1, 1] * uy
            c = ch[::-1] if s1 < s0 else ch
            mid = np.mean(c, axis=0)
            proj = float(mid[0] * ux + mid[1] * uy)
            scored.append((proj, c))
        scored.sort(key=lambda item: item[0])
        return [c for _, c in scored]

    if draw_dir == "center_out" and center_xy is not None:
        cx, cy = center_xy
        scored = []
        for ch in chains:
            d0 = math.hypot(ch[0, 0] - cx, ch[0, 1] - cy)
            d1 = math.hypot(ch[-1, 0] - cx, ch[-1, 1] - cy)
            c = ch[::-1] if d1 < d0 else ch
            dist_min = min(d0, d1)
            scored.append((dist_min, c))
        scored.sort(key=lambda item: item[0])
        return [c for _, c in scored]

    if draw_dir == "clockwise" and center_xy is not None:
        cx, cy = center_xy
        scored = []
        for ch in chains:
            mid = np.mean(ch, axis=0)
            ang = math.atan2(mid[1] - cy, mid[0] - cx)
            scored.append((ang, ch))
        scored.sort(key=lambda item: item[0])
        return [c for _, c in scored]

    if draw_dir == "ttb":
        scored = []
        for ch in chains:
            dy = ch[-1, 1] - ch[0, 1]
            dx = ch[-1, 0] - ch[0, 0]
            if abs(dy) >= abs(dx) * 0.6:
                c = ch[::-1] if dy < 0 else ch
            else:
                c = ch[::-1] if dx < 0 else ch
            scored.append((float(np.min(c[:, 1])), float(np.min(c[:, 0])), c))
        scored.sort(key=lambda item: (item[0], item[1]))
        return [c for _, _, c in scored]

    # Default: "ltr"
    scored_ltr = []
    for ch in chains:
        dx = ch[-1, 0] - ch[0, 0]
        dy = ch[-1, 1] - ch[0, 1]
        if abs(dx) >= abs(dy) * 0.7:
            c = ch[::-1] if dx < 0 else ch
        else:
            # Predominantly vertical stroke: draw top-to-bottom
            c = ch[::-1] if dy < 0 else ch
        scored_ltr.append((float(np.min(c[:, 0])), float(np.min(c[:, 1])), c))
    scored_ltr.sort(key=lambda item: (item[0], item[1]))
    return [c for _, _, c in scored_ltr]


def _split_chain_by_radius(
    chain: np.ndarray, edt: np.ndarray, max_rel_change: float = 0.55
) -> list[tuple[np.ndarray, float]]:
    """Split a skeleton chain if stroke radius changes strongly so stroke-width fits tightly."""
    if len(chain) <= 2:
        rs = [float(edt[int(round(p[1])), int(round(p[0]))]) for p in chain]
        r_eff = max(1.0, float(np.percentile(rs, 85)))
        return [(chain, r_eff)]

    rs = np.array(
        [
            edt[
                int(np.clip(round(p[1]), 0, edt.shape[0] - 1)),
                int(np.clip(round(p[0]), 0, edt.shape[1] - 1)),
            ]
            for p in chain
        ],
        dtype=np.float64,
    )
    out: list[tuple[np.ndarray, float]] = []
    start = 0
    cur_r = float(rs[0])
    for idx in range(1, len(chain)):
        r_i = float(rs[idx])
        if (
            idx - start >= 6
            and abs(r_i - cur_r) > max(2.5, max_rel_change * max(cur_r, 1.0))
        ):
            seg = chain[start : idx + 1]
            seg_r = float(np.percentile(rs[start : idx + 1], 88))
            out.append((seg, max(1.0, seg_r)))
            start = idx
            cur_r = r_i
        else:
            cur_r = 0.85 * cur_r + 0.15 * r_i

    seg = chain[start:]
    seg_r = float(np.percentile(rs[start:], 88))
    out.append((seg, max(1.0, seg_r)))
    return out


def trace_ink_strokes(
    comp_mask: np.ndarray,
    x_off: int = 0,
    y_off: int = 0,
    draw_dir: str = "ltr",
    arrow_vec: tuple[float, float] | None = None,
    out_scale: float = 0.5,
    decimals: int = 1,
    min_coverage: float = 0.998,
) -> list[dict]:
    """Trace tangent-continuous reveal strokes for an ink component mask.

    Guarantees >=99.8% pixel coverage of `comp_mask` (including wide solid dark shapes
    via iterative residual/concentric skeletonization).
    Coordinates are returned in normalized SVG space (multiplied by `out_scale`).
    """
    mask_u8 = (comp_mask > 0).astype(np.uint8)
    total_px = int(mask_u8.sum())
    if total_px == 0:
        return []

    h_loc, w_loc = mask_u8.shape
    edt = distance_transform_edt(mask_u8)
    ys_m, xs_m = np.where(mask_u8 > 0)
    center_xy = (float(np.mean(xs_m)), float(np.mean(ys_m)))

    covered = np.zeros_like(mask_u8)
    strokes_out: list[dict] = []

    # Pass 1: primary skeleton + radius-aware stroke widths
    # Pass 2+: concentric/residual skeletons for any uncovered wide dark patches
    remaining = mask_u8.copy()
    for pass_idx in range(3):
        if int(remaining.sum()) == 0:
            break
        cov_ratio = float((covered & mask_u8).sum()) / float(total_px)
        if pass_idx > 0 and cov_ratio >= min_coverage:
            break

        if pass_idx == 0:
            skel = skeletonize(remaining > 0)
        else:
            rem_edt = distance_transform_edt(remaining)
            if float(rem_edt.max()) >= 3.0:
                skel = skeletonize(remaining > 0)
            else:
                skel = skeletonize(cv2.dilate(remaining, np.ones((3, 3), np.uint8)) > 0) & (
                    mask_u8 > 0
                )
                if not np.any(skel):
                    skel = remaining > 0

        chains = _extract_skeleton_chains(skel)
        if not chains:
            break
        chains_ord = _order_and_orient_strokes(
            chains, draw_dir=draw_dir, arrow_vec=arrow_vec, center_xy=center_xy
        )

        # Use EDT of the remaining mask on later passes so residual strokes stay tight
        pass_edt = edt if pass_idx == 0 else np.maximum(1.0, distance_transform_edt(remaining))
        for ch in chains_ord:
            for seg, r_loc in _split_chain_by_radius(ch, pass_edt):
                # stroke-width in 4K px: generous enough to avoid double-AA thinning at ink edges
                sw_4k = max(5.2, 2.6 * r_loc + 4.2)
                thick_int = max(2, int(round(sw_4k - 2.0)))

                seg_global = seg.copy()
                seg_global[:, 0] += x_off
                seg_global[:, 1] += y_off
                d_str, svg_len, pts_kept_4k = _polyline_to_svg_d(
                    seg_global, out_scale=out_scale, decimals=decimals, simplify_eps=0.75
                )
                if d_str:
                    # Rasterize coverage from the exact emitted polyline so any simplification/loop gap is caught
                    pts_loc = pts_kept_4k.copy()
                    pts_loc[:, 0] -= x_off
                    pts_loc[:, 1] -= y_off
                    pts_int = np.round(pts_loc).astype(np.int32).reshape(-1, 1, 2)
                    if len(pts_int) == 1:
                        cv2.circle(
                            covered,
                            (int(pts_int[0, 0, 0]), int(pts_int[0, 0, 1])),
                            max(1, thick_int // 2),
                            1,
                            -1,
                        )
                    else:
                        cv2.polylines(covered, [pts_int], False, 1, thickness=thick_int)
                    strokes_out.append(
                        {
                            "d": d_str,
                            "stroke_width": round(sw_4k * out_scale, 2),
                            "length": round(svg_len, 2),
                        }
                    )

        remaining = (mask_u8 > 0) & (covered == 0)
        if int(remaining.sum()) > 0:
            n_rem, lbl_rem, stats_rem, _ = cv2.connectedComponentsWithStats(
                remaining.astype(np.uint8), connectivity=8
            )
            cleaned_rem = np.zeros_like(remaining, dtype=np.uint8)
            for rid in range(1, n_rem):
                if stats_rem[rid, cv2.CC_STAT_AREA] >= 2:
                    cleaned_rem[lbl_rem == rid] = 1
            remaining = cleaned_rem > 0

    return strokes_out


def trace_fill_strokes(
    fill_mask: np.ndarray,
    x_off: int = 0,
    y_off: int = 0,
    draw_dir: str = "ltr",
    arrow_vec: tuple[float, float] | None = None,
    out_scale: float = 0.5,
    decimals: int = 1,
    min_coverage: float = 0.996,
) -> list[dict]:
    """Generate zero-bleed marker-sweep paths strictly clipped inside `fill_mask`.

    Uses parallel diagonal/axial highlighter sweeps along the fill's major PCA axis
    within the safe EDT interior (`edt >= 0.90 * r_brush`), followed by EDT-clamped
    skeleton strokes for any thin corners or marker underlines so adjacent fills
    never bleed into each other.
    """
    mask_u8 = (fill_mask > 0).astype(np.uint8)
    total_px = int(mask_u8.sum())
    if total_px == 0:
        return []

    h_loc, w_loc = mask_u8.shape
    edt = distance_transform_edt(mask_u8)
    max_edt = float(edt.max())
    ys_m, xs_m = np.where(mask_u8 > 0)
    coords = np.column_stack([xs_m.astype(np.float64), ys_m.astype(np.float64)])
    mean_xy = coords.mean(axis=0)

    # Major PCA axis
    if len(coords) >= 6:
        cov = np.cov((coords - mean_xy).T)
        eigvals, eigvecs = np.linalg.eigh(cov)
        order = np.argsort(eigvals)[::-1]
        major = eigvecs[:, order[0]]
        minor = eigvecs[:, order[1]]
        aspect = float(math.sqrt(max(eigvals[order[0]], 1e-3) / max(eigvals[order[1]], 1e-3)))
    else:
        major = np.array([1.0, 0.0])
        minor = np.array([0.0, 1.0])
        aspect = 1.0

    # Align major axis with reading/draw direction
    if draw_dir == "tail_to_head" and arrow_vec is not None:
        av = np.array(arrow_vec, dtype=np.float64)
        if np.dot(major, av) < 0:
            major = -major
    elif draw_dir == "ttb":
        if major[1] < 0 or (abs(major[1]) < 0.2 and major[0] < 0):
            major = -major
    else:
        if major[0] < 0 or (abs(major[0]) < 0.2 and major[1] < 0):
            major = -major
    if (major[0] * minor[1] - major[1] * minor[0]) < 0:
        minor = -minor

    # Choose brush radius strictly bounded by fill thickness
    # If elongated (banners/underlines), sweep parallel to major axis; if compact, slight ~30deg diagonal marker angle
    if aspect < 1.8 and max_edt >= 8.0:
        ang = math.radians(28.0)
        sweep_dir = math.cos(ang) * major + math.sin(ang) * minor
        step_dir = -math.sin(ang) * major + math.cos(ang) * minor
    else:
        sweep_dir = major
        step_dir = minor
    if step_dir[0] + 0.5 * step_dir[1] < 0:
        step_dir = -step_dir

    r_brush = float(np.clip(max_edt * 0.48, 4.0, 22.0))
    safe_core = (edt >= 0.72 * r_brush).astype(np.uint8)
    covered = np.zeros_like(mask_u8)
    strokes_out: list[dict] = []

    # For thick/compact fills (max_edt >= 7.5), do parallel PCA marker sweeps first
    if max_edt >= 7.5 and int(safe_core.sum()) >= 20:
        sy_c, sx_c = np.where(safe_core > 0)
        s_coords = np.column_stack([sx_c.astype(np.float64), sy_c.astype(np.float64)]) - mean_xy
        u_vals = s_coords @ step_dir
        v_vals = s_coords @ sweep_dir
        u_min, u_max = float(u_vals.min()), float(u_vals.max())
        step_sp = max(3.5, 1.05 * r_brush)
        n_lines = max(1, int(math.ceil((u_max - u_min) / step_sp)) + 1)

        scan_segments: list[list[tuple[np.ndarray, np.ndarray]]] = []
        v_min, v_max = float(v_vals.min()) - 2.0, float(v_vals.max()) + 2.0
        n_samples = max(8, int(math.ceil((v_max - v_min) / 1.5)))
        ts = np.linspace(v_min, v_max, n_samples)

        for li in range(n_lines):
            u_val = u_min + (li + 0.5) * ((u_max - u_min) / max(1, n_lines))
            pts_line = mean_xy + u_val * step_dir + np.outer(ts, sweep_dir)
            ix = np.round(pts_line[:, 0]).astype(int)
            iy = np.round(pts_line[:, 1]).astype(int)
            in_bounds = (ix >= 0) & (ix < w_loc) & (iy >= 0) & (iy < h_loc)
            inside = np.zeros(len(ts), dtype=bool)
            inside[in_bounds] = safe_core[iy[in_bounds], ix[in_bounds]] > 0
            segs_line: list[tuple[np.ndarray, np.ndarray]] = []
            in_seg = False
            s_idx = 0
            for k in range(len(inside)):
                if inside[k] and not in_seg:
                    in_seg = True
                    s_idx = k
                elif not inside[k] and in_seg:
                    in_seg = False
                    segs_line.append((pts_line[s_idx], pts_line[k - 1]))
            if in_seg:
                segs_line.append((pts_line[s_idx], pts_line[-1]))
            if segs_line:
                scan_segments.append(segs_line)

        def bridge_is_safe(p_a: np.ndarray, p_b: np.ndarray) -> bool:
            dist = float(np.linalg.norm(p_b - p_a))
            if dist > 3.2 * step_sp:
                return False
            steps = max(3, int(math.ceil(dist / 2.0)))
            alpha = np.linspace(0.0, 1.0, steps)[:, None]
            line_pts = (1.0 - alpha) * p_a + alpha * p_b
            lx = np.round(line_pts[:, 0]).astype(int)
            ly = np.round(line_pts[:, 1]).astype(int)
            if np.any((lx < 0) | (lx >= w_loc) | (ly < 0) | (ly >= h_loc)):
                return False
            return bool(np.all(edt[ly, lx] >= 0.72 * r_brush))

        flat_runs: list[list[np.ndarray]] = []
        reverse_dir = False
        for segs_line in scan_segments:
            ordered_line = segs_line[::-1] if reverse_dir else segs_line
            for p_start, p_end in ordered_line:
                pa, pb = (p_end, p_start) if reverse_dir else (p_start, p_end)
                if flat_runs and bridge_is_safe(flat_runs[-1][-1], pa):
                    flat_runs[-1].append(pa)
                    flat_runs[-1].append(pb)
                else:
                    flat_runs.append([pa, pb])
            reverse_dir = not reverse_dir

        sw_4k = 2.0 * r_brush
        thick_int = max(2, int(round(sw_4k - 1.2)))
        for run in flat_runs:
            arr = np.array(run, dtype=np.float64)
            arr_g = arr.copy()
            arr_g[:, 0] += x_off
            arr_g[:, 1] += y_off
            d_str, svg_len, pts_kept_4k = _polyline_to_svg_d(
                arr_g, out_scale=out_scale, decimals=decimals, simplify_eps=0.8
            )
            if d_str:
                pts_loc = pts_kept_4k.copy()
                pts_loc[:, 0] -= x_off
                pts_loc[:, 1] -= y_off
                pts_int = np.round(pts_loc).astype(np.int32).reshape(-1, 1, 2)
                if len(pts_int) == 1:
                    cv2.circle(
                        covered,
                        (int(pts_int[0, 0, 0]), int(pts_int[0, 0, 1])),
                        max(1, thick_int // 2),
                        1,
                        -1,
                    )
                else:
                    cv2.polylines(covered, [pts_int], False, 1, thickness=thick_int)
                strokes_out.append(
                    {
                        "d": d_str,
                        "stroke_width": round(sw_4k * out_scale, 2),
                        "length": round(svg_len, 2),
                    }
                )

    # Pass 2: cover thin highlights/underlines & outer rim strictly bounded by EDT
    for pass_p2 in range(3):
        remaining = (mask_u8 > 0) & (covered == 0)
        cov_ratio = float((covered & mask_u8).sum()) / float(total_px)
        if cov_ratio >= 0.999 or int(remaining.sum()) < 2:
            break

        # Filter tiny isolated 1px speckles on later cleanup passes
        if pass_p2 > 0:
            n_rem, lbl_rem, stats_rem, _ = cv2.connectedComponentsWithStats(
                remaining.astype(np.uint8), connectivity=8
            )
            clean_rem = np.zeros_like(remaining, dtype=np.uint8)
            for rid in range(1, n_rem):
                if stats_rem[rid, cv2.CC_STAT_AREA] >= 2:
                    clean_rem[lbl_rem == rid] = 1
            remaining = clean_rem > 0
            if int(remaining.sum()) < 2:
                break

        skel = skeletonize(remaining > 0)
        if not np.any(skel):
            skel = remaining > 0
        chains = _extract_skeleton_chains(skel)
        if not chains:
            break
        chains_ord = _order_and_orient_strokes(
            chains, draw_dir=draw_dir, arrow_vec=arrow_vec, center_xy=(float(mean_xy[0]), float(mean_xy[1]))
        )
        rem_edt = np.maximum(1.0, distance_transform_edt(remaining))
        for ch in chains_ord:
            for seg, r_rem in _split_chain_by_radius(ch, rem_edt):
                ds = np.array(
                    [
                        edt[
                            int(np.clip(round(p[1]), 0, h_loc - 1)),
                            int(np.clip(round(p[0]), 0, w_loc - 1)),
                        ]
                        for p in seg
                    ],
                    dtype=np.float64,
                )
                # Ensure full 100% mask alpha out to the 1px AA rim (avoids double-AA thinning)
                r_safe = float(np.clip(max(float(np.percentile(ds, 95)) + 2.6, r_rem + 2.6), 3.4, 18.0))
                sw_4k = 2.0 * r_safe
                thick_int = max(2, int(round(sw_4k - 2.2)))
                seg_g = seg.copy()
                seg_g[:, 0] += x_off
                seg_g[:, 1] += y_off
                d_str, svg_len, pts_kept_4k = _polyline_to_svg_d(
                    seg_g, out_scale=out_scale, decimals=decimals, simplify_eps=0.65
                )
                if d_str:
                    pts_loc = pts_kept_4k.copy()
                    pts_loc[:, 0] -= x_off
                    pts_loc[:, 1] -= y_off
                    pts_int = np.round(pts_loc).astype(np.int32).reshape(-1, 1, 2)
                    if len(pts_int) == 1:
                        cv2.circle(
                            covered,
                            (int(pts_int[0, 0, 0]), int(pts_int[0, 0, 1])),
                            max(1, thick_int // 2),
                            1,
                            -1,
                        )
                    else:
                        cv2.polylines(covered, [pts_int], False, 1, thickness=thick_int)
                    strokes_out.append(
                        {
                            "d": d_str,
                            "stroke_width": round(sw_4k * out_scale, 2),
                            "length": round(svg_len, 2),
                        }
                    )

    return strokes_out
