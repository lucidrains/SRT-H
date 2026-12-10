"""Topological knot classification (Alexander determinant |Delta(-1)|, writhe) & wrap counting."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def gauss_linking_number(curve_a: np.ndarray, curve_b: np.ndarray, closed_a: bool = False, closed_b: bool = False) -> float:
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
    return float(np.sum(num / np.maximum(np.linalg.norm(r, axis = -1) ** 3, 1e-12)) / (4.0 * np.pi))


def shaft_wrap_count(suture_pts: np.ndarray, shaft_back: np.ndarray, shaft_tip: np.ndarray) -> float:
    """Analytical signed azimuthal winding count of a 3D suture around a driver shaft."""
    pts = np.asarray(suture_pts, dtype = np.float64)
    if len(pts) < 2:
        return 0.0
    p0 = np.asarray(shaft_back, dtype = np.float64)
    axis = np.asarray(shaft_tip, dtype = np.float64) - p0
    axis_len = np.linalg.norm(axis)
    if axis_len < 1e-8:
        return 0.0
    u = axis / axis_len
    rel = pts - p0[None, :]
    axial = rel @ u
    r_perp = rel - axial[:, None] * u[None, :]
    r_norm = np.linalg.norm(r_perp, axis = -1)

    total = 0.0
    for i in range(len(pts) - 1):
        a_mid = 0.5 * (axial[i] + axial[i + 1])
        if not (-0.015 <= a_mid <= axis_len + 0.015) or r_norm[i] < 1e-6 or r_norm[i + 1] < 1e-6:
            continue
        if 0.5 * (r_norm[i] + r_norm[i + 1]) > 0.030:
            continue
        total += float(np.arctan2(np.dot(u, np.cross(r_perp[i], r_perp[i + 1])), np.dot(r_perp[i], r_perp[i + 1])))
    return total / (2.0 * np.pi)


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
    writhe: int
    knot_radius: float
    compactness: float


def _close_open_suture(pts: np.ndarray, view_dir: np.ndarray) -> np.ndarray:
    center = pts.mean(axis = 0)
    R = max(float(np.linalg.norm(pts - center, axis = -1).max()), 0.02) * 6.0
    v = view_dir / max(np.linalg.norm(view_dir), 1e-12)

    def perp_unit(p, fallback):
        d = (p - center) - np.dot(p - center, v) * v
        if np.linalg.norm(d) < 1e-6:
            d = np.cross(v, fallback)
        return d / max(np.linalg.norm(d), 1e-9)

    u_s = perp_unit(pts[0], np.array([1.0, 0.0, 0.0]))
    u_e = perp_unit(pts[-1], np.array([0.0, 1.0, 0.0]))
    return np.vstack([
        pts,
        pts[-1] + u_e * R - v * R,
        center + 0.5 * (u_e + u_s) * (R * 1.4) - v * (R * 1.2),
        pts[0] + u_s * R - v * R,
    ])


def _extract_crossings(closed_pts: np.ndarray, view_dir: np.ndarray) -> list[Crossing]:
    v = view_dir / np.linalg.norm(view_dir)
    ref = np.array([0.0, 1.0, 0.0]) if abs(v[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    e1 = np.cross(ref, v); e1 /= np.linalg.norm(e1)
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
                pos3d = 0.5 * ((closed_pts[i] * (1 - t) + closed_pts[i2] * t) + (closed_pts[j] * (1 - u) + closed_pts[j2] * u))
                if z[i] * (1 - t) + z[i2] * t > z[j] * (1 - u) + z[j2] * u:
                    crossings.append(Crossing(i, j, t, u, 1 if denom > 0 else -1, pos3d))
                else:
                    crossings.append(Crossing(j, i, u, t, 1 if -denom > 0 else -1, pos3d))
    return crossings


def _reduce_gauss_code(crossings: list[Crossing]) -> list[tuple[int, bool, int]]:
    events = []
    for cid, c in enumerate(crossings):
        events.append((c.seg_over + c.t_over, cid, True, c.sign))
        events.append((c.seg_under + c.t_under, cid, False, c.sign))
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


def _alexander_det(code: list[tuple[int, bool, int]]) -> tuple[int, int, int]:
    if not code:
        return 0, 1, 0
    cids = sorted({e[0] for e in code})
    n = len(cids)
    if n < 3:
        return n, 1, 0
    cid_row = {cid: r for r, cid in enumerate(cids)}
    writhe = sum(next(e[2] for e in code if e[0] == cid) for cid in cids)
    under_idx = [i for i, (_, ov, _) in enumerate(code) if not ov]
    if len(under_idx) != n:
        return n, 1, writhe

    m = len(code)
    event_arc, arc_in, arc_out = [0] * m, {}, {}
    for k in range(n):
        su, eu = under_idx[k], under_idx[(k + 1) % n]
        arc_out[code[su][0]] = k
        arc_in[code[eu][0]] = k
        idx = (su + 1) % m
        while idx != eu:
            event_arc[idx] = k
            idx = (idx + 1) % m

    M = np.zeros((n, n), dtype = np.float64)
    for idx, (cid, ov, _) in enumerate(code):
        if ov:
            r = cid_row[cid]
            M[r, event_arc[idx]] += 2.0
            M[r, arc_in[cid]] -= 1.0
            M[r, arc_out[cid]] -= 1.0
    return n, max(1, int(round(abs(np.linalg.det(M[:-1, :-1]))))), int(writhe)


_VIEWS = np.array([
    [0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
    [0.577, 0.577, 0.577], [-0.577, 0.577, 0.577], [0.35, -0.75, 0.56], [-0.72, -0.28, 0.63],
], dtype = np.float64)


def classify_knot(suture_pts: np.ndarray, n_views: int = 7) -> KnotAnalysis:
    pts = np.asarray(suture_pts, dtype = np.float64)
    if len(pts) < 6:
        return KnotAnalysis('unknot', 0, 1, 0, 0.0, 0.0)

    best, best_cr = None, []
    for vd in _VIEWS[:n_views]:
        vd = vd / np.linalg.norm(vd)
        cr = _extract_crossings(_close_open_suture(pts, vd), vd)
        code = _reduce_gauss_code(cr)
        n_cr, det, writhe = _alexander_det(code)
        if best is None or (det > 1 and best[1] == 1) or (n_cr < best[0] and (det > 1 or best[1] == 1)):
            best = (n_cr, det, writhe)
            surv = {e[0] for e in code}
            n_real = len(pts) - 1
            best_cr = [cr[cid] for cid in surv if cr[cid].seg_over < n_real and cr[cid].seg_under < n_real]

    n_cr, det, writhe = best
    if best_cr:
        cpos = np.array([c.pos3d for c in best_cr])
        knot_r = float(np.linalg.norm(cpos - cpos.mean(axis = 0), axis = -1).max())
        slen = float(np.sum(np.linalg.norm(np.diff(pts, axis = 0), axis = -1)))
        compact = float(np.clip(1.0 - knot_r / max(slen * 0.25, 1e-4), 0.0, 1.0))
    else:
        knot_r, compact = 0.0, 0.0

    if det == 1 or n_cr < 3:
        name = 'unknot'
    elif det == 3:
        name = 'overhand'
    elif det == 5:
        name = 'figure_eight' if n_cr == 4 else 'double_overhand'
    elif det == 9:
        name = 'square_knot' if abs(writhe) <= 2 else 'granny_knot'
    elif det == 15:
        name = 'surgeons_knot' if abs(writhe) <= 4 else 'granny_surgeons'
    elif det == 25:
        name = 'double_square_knot' if abs(writhe) <= 2 else 'double_granny_knot'
    else:
        name = f'complex_knot_det{det}_c{n_cr}'

    return KnotAnalysis(name, n_cr, det, writhe, knot_r, compact)
