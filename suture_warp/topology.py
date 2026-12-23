"""Topological knot verification: multi-view Alexander Laurent polynomial Delta(t), writhe chirality,
Gauss linking number, barrel wrap counting, and open-loop portal geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from suture_warp.assets import exists, unit

# fast batched geometric signals

def shaft_wrap_count_batch(
    pos: np.ndarray,
    shaft_back: np.ndarray,
    shaft_tip: np.ndarray,
    *,
    max_radius: float = 0.032,
    axial_pad: float = 0.014,
) -> np.ndarray:
    """Vectorized analytical signed azimuthal winding count of (W, N, 3) suture around (W, 3) barrel."""
    p0 = np.asarray(shaft_back, dtype = np.float64)
    p1 = np.asarray(shaft_tip, dtype = np.float64)
    pts = np.asarray(pos, dtype = np.float64)
    if pts.ndim == 2:
        pts, p0, p1 = pts[None], p0[None], p1[None]

    axis = p1 - p0
    axis_len = np.linalg.norm(axis, axis = -1, keepdims = True)
    u = axis / np.maximum(axis_len, 1e-8)

    rel = pts - p0[:, None, :]
    axial = np.sum(rel * u[:, None, :], axis = -1)
    r_perp = rel - axial[:, :, None] * u[:, None, :]
    r_norm = np.linalg.norm(r_perp, axis = -1)

    a_mid = 0.5 * (axial[:, :-1] + axial[:, 1:])
    r_mid = 0.5 * (r_norm[:, :-1] + r_norm[:, 1:])
    mask = (
        (a_mid >= -axial_pad) & (a_mid <= axis_len + axial_pad)
        & (r_norm[:, :-1] > 1e-6) & (r_norm[:, 1:] > 1e-6) & (r_mid <= max_radius)
    )
    sin_p = np.sum(np.cross(r_perp[:, :-1], r_perp[:, 1:]) * u[:, None, :], axis = -1)
    cos_p = np.sum(r_perp[:, :-1] * r_perp[:, 1:], axis = -1)
    wraps = np.sum(np.where(mask, np.arctan2(sin_p, cos_p), 0.0), axis = -1) / (2.0 * math.pi)
    return np.where(axis_len[:, 0] > 1e-8, wraps, 0.0).astype(np.float32)


def shaft_wrap_count(suture_pts: np.ndarray, shaft_back: np.ndarray, shaft_tip: np.ndarray) -> float:
    return float(shaft_wrap_count_batch(suture_pts, shaft_back, shaft_tip)[0])


def gauss_linking_number(
    curve_a: np.ndarray,
    curve_b: np.ndarray,
    closed_a: bool = False,
    closed_b: bool = False,
) -> float:
    """Discrete Gauss linking integral between two 3D curves."""
    a, b = np.asarray(curve_a, dtype = np.float64), np.asarray(curve_b, dtype = np.float64)
    if closed_a:
        a = np.vstack([a, a[0]])
    if closed_b:
        b = np.vstack([b, b[0]])
    if len(a) < 2 or len(b) < 2:
        return 0.0
    da, db = np.diff(a, axis = 0), np.diff(b, axis = 0)
    r = 0.5 * (a[:-1] + a[1:])[:, None, :] - 0.5 * (b[:-1] + b[1:])[None, :, :]
    num = np.sum(r * np.cross(da[:, None, :], db[None, :, :]), axis = -1)
    denom = np.maximum(np.linalg.norm(r, axis = -1) ** 3, 1e-12)
    return float(np.sum(num / denom) / (4.0 * math.pi))


def loop_portal_metrics_batch(
    pos: np.ndarray,
    loop_start: int,
    loop_end: int,
    tip_idx: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Compute open-loop portal `(center, unit_normal, radius, tip_signed_height)`."""
    pts = np.asarray(pos, dtype = np.float64)
    if pts.ndim == 2:
        pts = pts[None]
    ring = pts[:, loop_start : loop_end + 1]
    center = ring.mean(axis = 1)
    rel = ring - center[:, None, :]
    area_vec = 0.5 * np.sum(np.cross(rel[:, :-1], rel[:, 1:]), axis = 1)
    area_norm = np.linalg.norm(area_vec, axis = -1, keepdims = True)
    normal = np.where(area_norm > 1e-10, area_vec / np.maximum(area_norm, 1e-10), np.array([[0., 0., 1.]]))
    radius = np.linalg.norm(rel, axis = -1).mean(axis = -1)
    tip_signed_h = np.sum((pts[:, tip_idx] - center) * normal, axis = -1)
    return (
        center.astype(np.float32),
        normal.astype(np.float32),
        radius.astype(np.float32),
        tip_signed_h.astype(np.float32),
    )


# multi-view Alexander Laurent polynomial Delta(t) + writhe chirality

@dataclass
class Crossing:
    seg_over: int
    seg_under: int
    t_over: float
    t_under: float
    sign: int
    pos3d: np.ndarray


@dataclass
class KnotAnalysis:
    knot_type: str
    crossings: int
    alexander_det: int
    alexander_poly: tuple[int, ...]
    writhe: int
    knot_radius: float
    compactness: float


_ALEXANDER_TABLE: dict[tuple[int, ...], tuple[str, int | None]] = {
    (1,):                            ('unknot', 0),
    (1, -1, 1):                      ('overhand', 3),
    (1, -3, 1):                      ('figure_eight', 4),
    (1, -1, 1, -1, 1):               ('double_overhand', 5),
    (2, -3, 2):                      ('twist_5_2', 5),
    (1, -1, 1, -1, 1, -1, 1):        ('triple_overhand', 7),
    (2, -5, 2):                      ('stevedore', 6),
    (1, -3, 3, -3, 1):               ('knot_6_2', 6),
    (1, -3, 5, -3, 1):               ('knot_6_3', 6),
    (1, -2, 3, -2, 1):               ('square_or_granny', 6),
    (1, -2, 3, -3, 3, -2, 1):        ('surgeons_or_granny_surg', 8),
    (1, -4, 5, -4, 1):               ('figure8_plus_overhand', 7),
    (1, -2, 3, -4, 5, -4, 3, -2, 1): ('double_square_or_granny', 10),
    (1, -6, 11, -6, 1):              ('double_figure_eight', 8),
    (1, -3, 6, -7, 6, -3, 1):        ('triple_overhand_sum', 9),
    (1, -3, 6, -8, 9, -8, 6, -3, 1): ('surgeons_211', 11),
}

_VIEWS = np.array([
    [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
    [0.577, 0.577, 0.577], [-0.577, 0.577, 0.577],
    [0.35, -0.75, 0.56], [-0.72, -0.28, 0.63],
    [0.22, 0.85, -0.48], [-0.41, 0.33, 0.85],
], dtype = np.float64)


def _close_open_suture(pts: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
    center = pts.mean(axis = 0)
    R = max(float(np.linalg.norm(pts - center, axis = -1).max()), 0.02) * 6.0
    v = unit(view_dir)

    def perp(p, fallback):
        d = (p - center) - np.dot(p - center, v) * v
        return unit(np.cross(v, fallback) if np.linalg.norm(d) < 1e-6 else d)

    u_s, u_e = perp(pts[0], np.array([1., 0., 0.])), perp(pts[-1], np.array([0., 1., 0.]))
    return np.vstack([
        pts,
        pts[-1] + u_e * R - v * R,
        center + 0.5 * (u_e + u_s) * (R * 1.4) - v * (R * 1.2),
        pts[0] + u_s * R - v * R,
    ])


def _extract_crossings(closed_pts: np.ndarray, view_dir: np.ndarray) -> list[Crossing]:
    v = unit(view_dir)
    ref = np.array([0., 1., 0.]) if abs(v[1]) < 0.9 else np.array([1., 0., 0.])
    e1 = unit(np.cross(ref, v))
    e2 = np.cross(v, e1)
    p2, z, n = np.column_stack([closed_pts @ e1, closed_pts @ e2]), closed_pts @ v, len(closed_pts)

    crossings: list[Crossing] = []
    for i in range(n):
        i2 = (i + 1) % n
        a, b = p2[i], p2[i2]
        ab = b - a
        ax0, ax1 = (a[0], b[0]) if a[0] < b[0] else (b[0], a[0])
        ay0, ay1 = (a[1], b[1]) if a[1] < b[1] else (b[1], a[1])
        for j in range(i + 2, n):
            j2 = (j + 1) % n
            if j2 == i:
                continue
            c, d = p2[j], p2[j2]
            if max(c[0], d[0]) < ax0 or min(c[0], d[0]) > ax1 or max(c[1], d[1]) < ay0 or min(c[1], d[1]) > ay1:
                continue
            cd = d - c
            denom = ab[0] * cd[1] - ab[1] * cd[0]
            if abs(denom) < 1e-12:
                continue
            ac = c - a
            t = (ac[0] * cd[1] - ac[1] * cd[0]) / denom
            u = (ac[0] * ab[1] - ac[1] * ab[0]) / denom
            if 1e-7 < t < 1.0 - 1e-7 and 1e-7 < u < 1.0 - 1e-7:
                p_over = closed_pts[i] * (1.0 - t) + closed_pts[i2] * t
                p_under = closed_pts[j] * (1.0 - u) + closed_pts[j2] * u
                pos3d = 0.5 * (p_over + p_under)
                if z[i] * (1.0 - t) + z[i2] * t > z[j] * (1.0 - u) + z[j2] * u:
                    crossings.append(Crossing(i, j, t, u, 1 if denom > 0 else -1, pos3d))
                else:
                    crossings.append(Crossing(j, i, u, t, 1 if -denom > 0 else -1, pos3d))
    return crossings


def _reduce_gauss_code(crossings: list[Crossing]) -> list[tuple[int, bool, int]]:
    events = []
    for cid, c in enumerate(crossings):
        events.extend(((c.seg_over + c.t_over, cid, True, c.sign), (c.seg_under + c.t_under, cid, False, c.sign)))
    events.sort(key = lambda e: e[0])
    seq = [(cid, ov, sgn) for _, cid, ov, sgn in events]

    changed = True
    while changed and seq:
        changed, m = False, len(seq)
        for k in range(m):
            if seq[k][0] == seq[(k + 1) % m][0]:
                cid = seq[k][0]
                seq = [e for e in seq if e[0] != cid]
                changed = True
                break
        if changed or len(seq) < 4:
            continue
        m = len(seq)
        over_p = {cid: idx for idx, (cid, ov, _) in enumerate(seq) if ov}
        under_p = {cid: idx for idx, (cid, ov, _) in enumerate(seq) if not ov}
        for k in range(m):
            c1, ov1, s1 = seq[k]
            c2, ov2, s2 = seq[(k + 1) % m]
            if c1 != c2 and ov1 == ov2 and s1 != s2:
                p1, p2 = (under_p[c1], under_p[c2]) if ov1 else (over_p[c1], over_p[c2])
                if (p1 - p2) % m == 1 or (p2 - p1) % m == 1:
                    seq = [e for e in seq if e[0] not in (c1, c2)]
                    changed = True
                    break
    return seq


def _normalize_alexander_poly(coeffs: np.ndarray) -> tuple[int, ...]:
    ints = [int(round(c)) for c in coeffs]
    while len(ints) > 1 and ints[0] == 0:
        ints.pop(0)
    while len(ints) > 1 and ints[-1] == 0:
        ints.pop()
    if not ints or all(c == 0 for c in ints):
        return (1,)
    return tuple(-c for c in ints) if ints[0] < 0 else tuple(ints)


def _alexander_polynomial(code: list[tuple[int, bool, int]]) -> tuple[int, int, tuple[int, ...], int]:
    """Compute `(n_crossings, |Delta(-1)|, canonical Delta(t), writhe)` via DFT Wirtinger/Fox determinant."""
    if not code:
        return 0, 1, (1,), 0
    cids = sorted({e[0] for e in code})
    n = len(cids)
    if n < 3:
        return n, 1, (1,), 0

    cid_row = {cid: r for r, cid in enumerate(cids)}
    writhe = int(sum(sgn for _, ov, sgn in code if ov))
    under_idx = [i for i, (_, ov, _) in enumerate(code) if not ov]
    if len(under_idx) != n:
        return n, 1, (1,), writhe

    m = len(code)
    event_arc, arc_in, arc_out = [0] * m, {}, {}
    for k in range(n):
        su, eu = under_idx[k], under_idx[(k + 1) % n]
        arc_out[code[su][0]], arc_in[code[eu][0]] = k, k
        idx = (su + 1) % m
        while idx != eu:
            event_arc[idx] = k
            idx = (idx + 1) % m

    A, B = np.zeros((n, n), dtype = np.complex128), np.zeros((n, n), dtype = np.complex128)
    for idx, (cid, ov, sgn) in enumerate(code):
        if ov:
            r, o, ai, ao = cid_row[cid], event_arc[idx], arc_in[cid], arc_out[cid]
            A[r, o] += 1.0
            B[r, o] -= 1.0
            if sgn > 0:
                B[r, ai] += 1.0
                A[r, ao] -= 1.0
            else:
                A[r, ai] -= 1.0
                B[r, ao] += 1.0

    A_sub, B_sub = A[:-1, :-1], B[:-1, :-1]
    det_m1 = max(1, int(round(abs(np.linalg.det(A_sub - B_sub).real))))
    L = 1
    while L < n + 2:
        L <<= 1
    omegas = np.exp(-2j * math.pi * np.arange(L, dtype = np.float64) / L)
    vals = np.array([np.linalg.det(A_sub + w * B_sub) for w in omegas], dtype = np.complex128)
    poly = _normalize_alexander_poly(np.fft.ifft(vals).real[:n])
    if abs(sum(((-1) ** i) * c for i, c in enumerate(poly))) != det_m1 and det_m1 > 1:
        poly = (det_m1,)
    return n, det_m1, poly, writhe


def _name_from_invariants(poly: tuple[int, ...], det: int, n_cr: int, writhe: int) -> str:
    if det == 1 or n_cr < 3:
        return 'unknot'
    entry = _ALEXANDER_TABLE.get(poly)
    if exists(entry):
        base = entry[0]
        if base == 'square_or_granny':
            return 'square_knot' if abs(writhe) <= 2 else 'granny_knot'
        if base == 'surgeons_or_granny_surg':
            return 'surgeons_knot' if abs(writhe) <= 4 else 'granny_surgeons'
        if base == 'double_square_or_granny':
            return 'double_square_knot' if abs(writhe) <= 3 else 'double_granny_knot'
        return base

    fallbacks = {
        3: 'overhand',
        5: 'figure_eight' if n_cr == 4 else 'double_overhand',
        7: 'twist_5_2' if n_cr == 5 else 'triple_overhand',
        9: 'square_knot' if abs(writhe) <= 2 else 'granny_knot',
        15: 'surgeons_knot' if abs(writhe) <= 4 else 'granny_surgeons',
        25: 'double_square_knot' if abs(writhe) <= 3 else 'double_granny_knot',
        45: 'surgeons_211',
    }
    return fallbacks.get(det, f'complex_knot_det{det}_c{n_cr}')


def classify_knot(suture_pts: np.ndarray, n_views: int = 7) -> KnotAnalysis:
    """Classify a 3D open suture curve via multi-view Alexander polynomial Delta(t) + writhe chirality."""
    pts = np.asarray(suture_pts, dtype = np.float64)
    if len(pts) < 6:
        return KnotAnalysis('unknot', 0, 1, (1,), 0, 0.0, 0.0)

    n_real = len(pts) - 1
    results = []
    for vd in _VIEWS[:n_views]:
        v = unit(vd)
        cr = _extract_crossings(_close_open_suture(pts, v), v)
        code = _reduce_gauss_code(cr)
        n_cr, det, poly, writhe = _alexander_polynomial(code)
        surv = {e[0] for e in code}
        real_cr = [cr[cid] for cid in surv if cr[cid].seg_over < n_real and cr[cid].seg_under < n_real]
        results.append((n_cr, det, poly, writhe, real_cr))

    non_triv = [r for r in results if r[1] > 1]
    if non_triv:
        counts: dict[tuple[int, ...], int] = {}
        for r in non_triv:
            counts[r[2]] = counts.get(r[2], 0) + 1
        best_poly = max(counts, key = lambda p: (counts[p], sum(abs(c) for c in p)))
        n_cr, det, poly, writhe, best_cr = min((r for r in non_triv if r[2] == best_poly), key = lambda r: r[0])
    else:
        n_cr, det, poly, writhe, best_cr = min(results, key = lambda r: r[0])

    if best_cr:
        cpos = np.array([c.pos3d for c in best_cr])
        knot_r = float(np.linalg.norm(cpos - cpos.mean(axis = 0), axis = -1).max())
        slen = float(np.sum(np.linalg.norm(np.diff(pts, axis = 0), axis = -1)))
        compact = float(np.clip(1.0 - knot_r / max(slen * 0.25, 1e-4), 0.0, 1.0))
    else:
        knot_r, compact = 0.0, 0.0

    return KnotAnalysis(_name_from_invariants(poly, det, n_cr, writhe), n_cr, det, poly, writhe, knot_r, compact)


def classify_knot_fast(suture_pts: np.ndarray, *, min_det: int = 3, max_radius: float = 0.024) -> KnotAnalysis:
    """Fast exact verifier: screens canonical view first, then confirms with full multi-view Delta(t)."""
    pts = np.asarray(suture_pts, dtype = np.float64)
    vd = unit(np.array([0.05, 0.08, 1.0], dtype = np.float64))
    cr = _extract_crossings(_close_open_suture(pts, vd), vd)
    code = _reduce_gauss_code(cr)
    n_cr, det, poly, writhe = _alexander_polynomial(code)
    if det < min_det:
        return KnotAnalysis('unknot', n_cr, det, poly, writhe, 0.0, 0.0)
    surv = {e[0] for e in code}
    real_cr = [cr[cid] for cid in surv if cr[cid].seg_over < len(pts) - 1 and cr[cid].seg_under < len(pts) - 1]
    if real_cr:
        cpos = np.array([c.pos3d for c in real_cr])
        r0 = float(np.linalg.norm(cpos - cpos.mean(axis = 0), axis = -1).max())
        if r0 > max_radius * 1.35:
            return KnotAnalysis(_name_from_invariants(poly, det, n_cr, writhe), n_cr, det, poly, writhe, r0, 0.0)
    return classify_knot(pts)


def resample_polyline(pts: np.ndarray, n_pts: int) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis = 0), axis = -1))])
    s_new = np.linspace(0.0, s[-1], n_pts)
    return np.column_stack([np.interp(s_new, s, pts[:, k]) for k in range(3)])


# analytic 3D knot curve builders

def make_torus_2_q_curve(
    q: int,
    handed: int = 1,
    scale: float = 0.008,
    z_height: float = 0.032,
    tail_len: float = 0.028,
    n_pts: int = 64,
) -> np.ndarray:
    eps = 0.14 if q == 3 else 0.09
    t = np.linspace(eps, 2.0 * math.pi - eps, 72 if q == 3 else 96)
    r_maj, r_min = 1.45 * scale, 0.65 * scale
    cx, cy = (r_maj + r_min * np.cos(q * t)) * np.cos(2.0 * t), (r_maj + r_min * np.cos(q * t)) * np.sin(2.0 * t)
    mid = np.column_stack([-cy, cx * handed, r_min * np.sin(q * t) + z_height])

    y_crest = (r_maj + r_min) * handed * 1.05
    p_l1 = np.array([mid[0, 0] - 0.5 * tail_len, y_crest, z_height])
    p_l2 = np.array([mid[0, 0] - tail_len, 0.0, z_height])
    p_r1 = np.array([mid[-1, 0] + 0.5 * tail_len, y_crest, z_height])
    p_r2 = np.array([mid[-1, 0] + tail_len, 0.0, z_height])
    t0 = np.vstack([np.linspace(p_l2, p_l1, 8)[:-1], np.linspace(p_l1, mid[0], 8)[:-1]])
    t1 = np.vstack([np.linspace(mid[-1], p_r1, 8)[1:], np.linspace(p_r1, p_r2, 8)[1:]])
    return resample_polyline(np.vstack([t0, mid, t1]), n_pts)


def make_figure_eight_curve(
    scale: float = 0.0075,
    z_height: float = 0.032,
    tail_len: float = 0.028,
    n_pts: int = 64,
) -> np.ndarray:
    t = np.linspace(0.18, 2.0 * math.pi - 0.18, 72)
    mid = np.column_stack([
        scale * (2.0 + np.cos(2.0 * t)) * np.cos(3.0 * t) * 0.65,
        scale * (2.0 + np.cos(2.0 * t)) * np.sin(3.0 * t) * 0.65,
        scale * np.sin(4.0 * t) * 0.65 + z_height,
    ])
    t0 = np.linspace(mid[0] + unit(mid[0] - mid[1]) * tail_len, mid[0], 16)[:-1]
    t1 = np.linspace(mid[-1], mid[-1] + unit(mid[-1] - mid[-2]) * tail_len, 16)[1:]
    return resample_polyline(np.vstack([t0, mid, t1]), n_pts)


def make_connected_sum_curve(
    specs: list[tuple[int, int]],
    scale: float = 0.0062,
    z_height: float = 0.032,
    n_pts: int = 96,
) -> np.ndarray:
    """Connected sum of torus (2, 2*wraps+1) throws (e.g. [(1,+1),(1,-1)] = square, [(2,+1),(1,-1)] = surgeon's)."""
    parts, x_cursor = [], 0.0
    for k, (wraps, handed) in enumerate(specs):
        c = make_torus_2_q_curve(
            2 * wraps + 1, handed = handed, scale = scale,
            z_height = z_height, tail_len = 0.012, n_pts = 56,
        )
        c = c - np.array([c[0, 0] - x_cursor, 0.0, 0.0])
        if k > 0:
            parts.append(np.linspace(parts[-1][-1], c[0], 5)[1:-1])
        parts.append(c)
        x_cursor = float(c[-1, 0]) + 0.006
    full = np.vstack(parts)
    full[:, 0] -= 0.5 * (full[0, 0] + full[-1, 0])
    t0 = np.linspace(full[0] + np.array([-0.020, 0.0, 0.0]), full[0], 8)[:-1]
    t1 = np.linspace(full[-1], full[-1] + np.array([+0.020, 0.0, 0.0]), 8)[1:]
    return resample_polyline(np.vstack([t0, full, t1]), n_pts)
