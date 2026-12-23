from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Callable

import numpy as np

from suture_warp.assets import (
    ARC_END_DEG,
    ARC_R,
    ARC_START_DEG,
    BRIDGE_BOT_Z,
    CLEVIS_LEN,
    GRASP_LOCAL,
    HOLE_COL_HALF,
    HOLE_DX,
    JAW_PINCH_Z,
    L_GRASP_DEG,
    L_GRASP_LOCAL,
    NEEDLE_CENTER,
    R_GRASP_DEG,
    RCM_LEFT,
    RCM_RIGHT,
    SKIN_CENTER,
    SKIN_TOP,
    SWAGE_LOCAL,
    TIP_DIR_LOCAL,
    TIP_LOCAL,
    TUNNEL_FLOOR_Z,
    default,
    exists,
    unit,
)
from suture_warp.env import (
    CTRL_HI,
    CTRL_LO,
    batch_exp_so3,
    dvrk_fk_batch,
    rot_z,
    solve_dvrk_ik_batch,
)
from suture_warp.knot_physics import (
    BatchedKnotPhysics,
    KnotPhysicsConfig,
    N_NODES,
    N_SEGS,
    dvrk_endowrist_barrel_frames_batch,
    is_threaded_through_skin_batch,
)
from suture_warp.topology import (
    KnotAnalysis,
    classify_knot,
    classify_knot_fast,
    loop_portal_metrics_batch,
    make_connected_sum_curve,
    make_figure_eight_curve,
    make_torus_2_q_curve,
    resample_polyline,
    shaft_wrap_count_batch,
)

# helpers

def _v3(x: float, y: float, z: float) -> np.ndarray:
    return np.array([x, y, z], dtype = np.float32)


def _pinned(*indices: int) -> np.ndarray:
    mask = np.zeros(N_NODES, dtype = bool)
    if indices:
        mask[list(indices)] = True
    return mask


def _shift(rng: np.random.Generator, lo: list[float], hi: list[float], dr: bool) -> np.ndarray:
    return rng.uniform(lo, hi).astype(np.float32) if dr else np.zeros(3, dtype = np.float32)


def _clip_pos(p: np.ndarray, margin: float = 0.004) -> np.ndarray:
    return np.clip(p, KNOT_POS_LO + margin, KNOT_POS_HI - margin).astype(np.float32)


def _rand_pos(rng: np.random.Generator, dr: bool, fallback: np.ndarray) -> np.ndarray:
    return rng.uniform(KNOT_POS_LO + 0.006, KNOT_POS_HI - 0.006).astype(np.float32) if dr else fallback.copy()


def _seg_lengths(pts: np.ndarray) -> np.ndarray:
    return np.maximum(np.linalg.norm(np.diff(pts, axis = 0), axis = -1), 1e-4).astype(np.float32)


# constants

ATOMIC_SKILLS = ('grasp_reach', 'wind', 'thread_through', 'tension_lock')
ALL_TASKS = ATOMIC_SKILLS + ('skin_stitch', 'compose')
SKILL_TO_ID = {s: i for i, s in enumerate(ATOMIC_SKILLS)}

TOPO_TARGETS: dict[str, dict] = {
    'overhand':             dict(knot_type = 'overhand',        det = 3,  writhe_sign = -1, crossings = 3, dermal = False),
    'overhand_left':        dict(knot_type = 'overhand',        det = 3,  writhe_sign = +1, crossings = 3, dermal = False),
    'double_overhand':      dict(knot_type = 'double_overhand', det = 5,  writhe_sign = -1, crossings = 5, dermal = False),
    'figure_eight':         dict(knot_type = 'figure_eight',    det = 5,  writhe_sign = 0,  crossings = 4, dermal = False),
    'square_knot':          dict(knot_type = 'square_knot',     det = 9,  writhe_sign = 0,  crossings = 6, dermal = False),
    'granny_knot':          dict(knot_type = 'granny_knot',     det = 9,  writhe_sign = -1, crossings = 6, dermal = False),
    'surgeons_knot':        dict(knot_type = 'surgeons_knot',   det = 15, writhe_sign = 0,  crossings = 8, dermal = False),
    'skin_overhand':        dict(knot_type = 'overhand',        det = 3,  writhe_sign = -1, crossings = 3, dermal = True),
    'skin_double_overhand': dict(knot_type = 'double_overhand', det = 5,  writhe_sign = -1, crossings = 5, dermal = True),
}

KNOT_POS_LO = _v3(-0.072, -0.056, SKIN_TOP + 0.002)
KNOT_POS_HI = _v3(+0.072, +0.056, SKIN_TOP + 0.078)
KNOT_POS_SCALE = 0.0046
KNOT_ROT_SCALE = 0.08
KNOT_JAW_SCALE = 0.22

JAW_CLOSED = -0.09
JAW_OPEN = 0.44
BARREL_LEN = 0.110
Z0_WORK = float(SKIN_TOP + 0.024)
SUB16 = np.linspace(0, N_NODES - 1, 16).round().astype(np.int32)

OBS_DIM = 104
ACT_DIM = 14

_DZ_PIVOT = math.sqrt(ARC_R ** 2 - HOLE_DX ** 2)
_SKIN_XY = np.array([float(SKIN_CENTER[0]), float(SKIN_CENTER[1])], dtype = np.float32)
_SKIN_ORIGIN = _v3(float(SKIN_CENTER[0]), float(SKIN_CENTER[1]), SKIN_TOP + 0.013)
_NEEDLE_ANG32 = np.radians(np.linspace(ARC_START_DEG, ARC_END_DEG, 32))
_NEEDLE_PTS33 = np.vstack([
    np.column_stack([
        ARC_R * np.cos(_NEEDLE_ANG32) - NEEDLE_CENTER[0],
        ARC_R * np.sin(_NEEDLE_ANG32) - NEEDLE_CENTER[1],
        np.zeros(32),
    ]),
    (TIP_LOCAL + TIP_DIR_LOCAL * 0.0014)[None],
]).astype(np.float32)
_NEEDLE_ORIGIN_LOCAL = np.array([-NEEDLE_CENTER[0], -NEEDLE_CENTER[1], 0.0], dtype = np.float64)
_NEEDLE_REF_L2R = np.array([[-1., 0., 0.], [0., 0., 1.], [0., 1., 0.]], dtype = np.float64)


# kinematics & symmetry

def make_barrel_rot(direction: np.ndarray, up: np.ndarray = np.array([0., 0., 1.])) -> np.ndarray:
    ez = unit(np.asarray(direction, dtype = np.float64))
    ex = np.cross(np.asarray(up, dtype = np.float64), ez)
    if float(np.linalg.norm(ex)) < 1e-6:
        ex = np.cross(np.array([0., 1., 0.]), ez)
    ex = unit(ex)
    return np.column_stack([ex, np.cross(ez, ex), ez]).astype(np.float32)


R_VERT = make_barrel_rot(np.array([0., 0., -1.]), up = np.array([0., 1., 0.]))
R_TO_L = make_barrel_rot(np.array([-1., 0., 0.]))
R_TO_R = make_barrel_rot(np.array([+1., 0., 0.]))


def _jaw_clamp_in_needle(deg: float) -> np.ndarray:
    a = math.radians(deg)
    return np.array([
        [math.sin(a),  math.cos(a), 0.],
        [-math.cos(a), math.sin(a), 0.],
        [0.,           0.,          1.],
    ], dtype = np.float64)


_R_L_IN_N_DRIVE = _jaw_clamp_in_needle(R_GRASP_DEG)
_R_R_IN_N_HAND = _jaw_clamp_in_needle(L_GRASP_DEG)


def make_dvrk_ctrl(
    p_l: np.ndarray,
    R_l: np.ndarray,
    j_l: float | np.ndarray,
    p_r: np.ndarray,
    R_r: np.ndarray,
    j_r: float | np.ndarray,
) -> np.ndarray:
    single = np.asarray(p_l).ndim == 1
    pl = np.atleast_2d(np.asarray(p_l, dtype = np.float32))
    pr = np.atleast_2d(np.asarray(p_r, dtype = np.float32))
    Rl = np.asarray(R_l, dtype = np.float32)
    Rr = np.asarray(R_r, dtype = np.float32)
    Rl = Rl[None] if Rl.ndim == 2 else Rl
    Rr = Rr[None] if Rr.ndim == 2 else Rr

    n = pl.shape[0]
    jl = np.full(n, float(j_l), dtype = np.float32) if np.ndim(j_l) == 0 else np.asarray(j_l, dtype = np.float32)
    jr = np.full(n, float(j_r), dtype = np.float32) if np.ndim(j_r) == 0 else np.asarray(j_r, dtype = np.float32)

    ql = solve_dvrk_ik_batch(RCM_LEFT, pl, Rl)
    qr = solve_dvrk_ik_batch(RCM_RIGHT, pr, Rr)
    ctrl = np.concatenate([ql, jl[:, None], jl[:, None], qr, jr[:, None], jr[:, None]], axis = -1).astype(np.float32)
    ctrl = np.clip(ctrl, CTRL_LO[None], CTRL_HI[None])
    return ctrl[0] if single else ctrl


def _enforce_jaw_skin_clearance(
    p: np.ndarray,
    R: np.ndarray,
    j: np.ndarray,
    *,
    is_left: bool,
    z_floor: float = SKIN_TOP + 0.0009,
) -> np.ndarray:
    jlen = 0.0145 if is_left else 0.0115
    ja = np.maximum(0.0, j)
    rx, ry, rz = R[:, :, 0], R[:, :, 1], R[:, :, 2]
    p_hinge = p - rz * JAW_PINCH_Z
    p_clev = p_hinge - rz * CLEVIS_LEN
    lat = (jlen * np.sin(ja) + 0.0014)[:, None]
    fwd = (jlen * np.cos(ja))[:, None]

    over_pad = (np.abs(p[:, 0] - float(_SKIN_XY[0])) <= 0.036) & (np.abs(p[:, 1] - float(_SKIN_XY[1])) <= 0.040)
    z_lim = np.where(over_pad, float(z_floor), float(SKIN_TOP - 0.006))
    min_z = np.minimum.reduce([
        p_hinge[:, 2] - 0.0024,
        p_clev[:, 2] - 0.0029,
        (p_hinge + ry * lat + rz * fwd)[:, 2] - 0.0010,
        (p_hinge - ry * lat + rz * fwd)[:, 2] - 0.0010,
        p[:, 2] - np.abs(rx[:, 2]) * 0.0018 - 0.0008,
    ])
    lift = np.maximum(0.0, z_lim - min_z)
    if np.any(lift > 0.0):
        p = p.copy()
        p[:, 2] = np.minimum(p[:, 2] + lift, float(KNOT_POS_HI[2]))
    return p


def apply_knot_delta(ctrl: np.ndarray, actions: np.ndarray) -> np.ndarray:
    a = np.clip(np.asarray(actions, dtype = np.float32), -1., 1.)
    arms = (
        (RCM_LEFT,  slice(0, 6),  6,  0, True),
        (RCM_RIGHT, slice(8, 14), 14, 7, False),
    )
    parts = []
    for rcm, sl_q, jaw_i, a0, is_left in arms:
        p, R = dvrk_fk_batch(rcm, ctrl[:, sl_q])
        p = np.clip(p + a[:, a0 : a0 + 3] * KNOT_POS_SCALE, KNOT_POS_LO[None], KNOT_POS_HI[None])
        R = batch_exp_so3(a[:, a0 + 3 : a0 + 6] * KNOT_ROT_SCALE) @ R
        j = np.clip(ctrl[:, jaw_i] + a[:, a0 + 6] * KNOT_JAW_SCALE, -0.09, 0.54)
        p = _enforce_jaw_skin_clearance(p, R, j, is_left = is_left)
        q6 = solve_dvrk_ik_batch(rcm, p, R)
        parts.extend([q6, j[:, None], j[:, None]])
    return np.clip(np.concatenate(parts, axis = -1), CTRL_LO[None], CTRL_HI[None]).astype(np.float32)


def mirror_action(act14: np.ndarray) -> np.ndarray:
    a = np.asarray(act14, dtype = np.float32)
    sgn = np.array([-1., 1., 1., 1., -1., -1., 1.], dtype = np.float32)
    return np.concatenate([a[..., 7:14] * sgn, a[..., 0:7] * sgn], axis = -1)


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    x = np.asarray(obs, dtype = np.float32)
    out = x.copy()
    for dst, src, span, flips in (
        (0, 12, 12, [0, 3, 6]), (12, 0, 12, [0, 3, 6]),
        (82, 88, 6, [0, 3]),    (88, 82, 6, [0, 3]),
        (94, 97, 3, [0]),       (97, 94, 3, [0]),
    ):
        blk = x[..., src : src + span].copy()
        blk[..., flips] *= -1.0
        out[..., dst : dst + span] = blk
    out[..., 24:75:3] *= -1.0
    out[..., 100], out[..., 101] = x[..., 101], x[..., 100]
    out[..., 102] = -x[..., 102]
    return out


def verify_topo_target(ka: KnotAnalysis, target_name: str, *, max_radius: float | None = None) -> bool:
    spec = TOPO_TARGETS.get(target_name)
    r_lim = default(max_radius, 0.021 if (exists(spec) and spec['det'] >= 9) else 0.015)
    if ka.knot_radius > r_lim or ka.alexander_det < 3:
        return False
    if not exists(spec):
        return True
    ws = spec['writhe_sign']
    return (ka.knot_type == spec['knot_type']) and (ws == 0 or (ka.writhe * ws > 0))


# curved CT-1 needle & 33-point zero-gap dermal collision

def needle_arc_pose_l2r(
    phi_deg: float,
    center_xy: np.ndarray | tuple[float, float] = (float(SKIN_CENTER[0]), float(SKIN_CENTER[1])),
) -> tuple[np.ndarray, np.ndarray]:
    hx, hy = float(center_xy[0]), float(center_xy[1])
    pivot = np.array([hx, hy, SKIN_TOP + _DZ_PIVOT], dtype = np.float64)
    R = (_NEEDLE_REF_L2R @ rot_z(math.radians(phi_deg))).astype(np.float32)
    pos = (pivot - R.astype(np.float64) @ _NEEDLE_ORIGIN_LOCAL).astype(np.float32)
    return pos, R


def needle_collision_free_batch(
    n_pos: np.ndarray,
    n_mat: np.ndarray,
    center_xy: np.ndarray,
    *,
    hole_dx: float = HOLE_DX,
    hole_r: float = HOLE_COL_HALF,
) -> np.ndarray:
    pts_w = n_pos[:, None, :] + np.einsum('wij,kj->wki', n_mat, _NEEDLE_PTS33)
    x, y, z = pts_w[:, :, 0], pts_w[:, :, 1], pts_w[:, :, 2]
    hx, hy = center_xy[:, 0:1], center_xy[:, 1:2]

    above = z >= SKIN_TOP - 0.0001
    in_hole_l = np.hypot(x - (hx - hole_dx), y - hy) <= hole_r
    in_hole_r = np.hypot(x - (hx + hole_dx), y - hy) <= hole_r
    bore = (in_hole_l | in_hole_r) & (z >= TUNNEL_FLOOR_Z + 0.0003)
    sub = (
        (z <= BRIDGE_BOT_Z + 0.0001)
        & (z >= TUNNEL_FLOOR_Z + 0.0003)
        & (np.abs(x - hx) <= hole_dx + hole_r)
        & (np.abs(y - hy) <= hole_r)
    )
    return np.all(above | bore | sub, axis = -1)


def default_knot_physics_config() -> KnotPhysicsConfig:
    return KnotPhysicsConfig(
        dt = 1.0 / 60.0, substeps = 16, solver_iters = 4, gravity_z = -0.8,
        suture_radius = 0.00072, suture_total_mass = 0.0006, bend_compliance = 2.6, damping = 5.5,
        suture_mu_s = 0.55, suture_mu_d = 0.46, tool_mu_s = 0.22, tool_mu_d = 0.16, tool_radius = 0.0022,
        floor_z = SKIN_TOP + 0.0009, floor_mu_s = 0.35, floor_mu_d = 0.28,
        grasp_radius = 0.0055, grasp_close_thresh = 0.22, grasp_open_thresh = 0.40,
    )


# curve builders for static initial-state distributions p_0(s_0 | w)

@dataclass
class FilamentResetState:
    pos: np.ndarray
    vel: np.ndarray
    rest_len: np.ndarray
    pinned: np.ndarray
    ctrl: np.ndarray
    grasp: np.ndarray
    skill: str
    node_a: int = 50
    node_b: int = 2
    goal_a: np.ndarray | None = None
    goal_b: np.ndarray | None = None
    arm_mode: int = 0
    target_turns: float = 1.0
    aperture_mode: int = 0
    target_spread: float = 0.076
    target_topo: str = 'overhand'
    min_det: int = 3
    dermal_on: bool = False
    dermal_xy: np.ndarray | None = None
    work_origin: np.ndarray | None = None
    needle_on: bool = False
    needle_pos: np.ndarray | None = None
    needle_mat: np.ndarray | None = None
    needle_holder: int = -1


def _dermal_bridge_waypoints(hx: float, hy: float, z_bot: float = 0.0140) -> tuple[np.ndarray, ...]:
    return (
        np.array([hx - HOLE_DX, hy, SKIN_TOP + 0.001]),
        np.array([hx - HOLE_DX, hy, z_bot]),
        np.array([hx + HOLE_DX, hy, z_bot]),
        np.array([hx + HOLE_DX, hy, SKIN_TOP + 0.001]),
    )


def _build_rod_helix(
    prefix: np.ndarray,
    p_rod_tip: np.ndarray,
    u: np.ndarray,
    signed_turns: float,
    *,
    ax0: float,
    ax_step: float,
    r_coil: float,
    total_len: float,
    bow_z: float,
    amp_cap: float,
    z_clip_from: int = 0,
) -> np.ndarray:
    u = unit(np.asarray(u, dtype = np.float64))
    e1 = unit(np.cross(np.array([0., 0., 1.], dtype = np.float64), u))
    e2 = np.cross(u, e1)

    abs_t, sgn = abs(float(signed_turns)), (1.0 if signed_turns >= 0.0 else -1.0)
    ax1 = max(0.008, ax0 - ax_step * min(abs_t, 2.0))
    n_h = max(2, int(round(20 * abs_t)) + 2)
    ths = np.linspace(-0.5 * math.pi, -0.5 * math.pi - sgn * 2.0 * math.pi * abs_t, n_h)
    helix = np.array([
        p_rod_tip + u * ax + (e1 * math.cos(th) + e2 * math.sin(th)) * r_coil
        for ax, th in zip(np.linspace(ax0, ax1, n_h), ths)
    ])

    radial_end = e1 * math.cos(float(ths[-1])) + e2 * math.sin(float(ths[-1]))
    raw_grip = p_rod_tip + u * max(0.006, ax1 - 0.002) + radial_end * (r_coil + 0.011) + np.array([0., 0., 0.002])
    p_grip = np.clip(raw_grip, KNOT_POS_LO + 0.006, KNOT_POS_HI - 0.006)
    p_grip[2] = max(float(p_grip[2]), SKIN_TOP + 0.006)

    pre = np.vstack([prefix, helix])
    pre_len = float(np.sum(np.linalg.norm(np.diff(pre, axis = 0), axis = -1)))
    rem = max(0.022, float(total_len) - pre_len)
    chord = float(np.linalg.norm(p_grip - helix[-1]))
    bow_dir = unit(u * 0.85 - e1 * (0.50 * sgn) + e2 * bow_z)
    amp = min(amp_cap, 0.5 * math.sqrt(max(0.0, rem * rem - chord * chord)))
    seg_out = np.array([
        (1.0 - s) * helix[-1] + s * p_grip + bow_dir * (amp * math.sin(math.pi * s))
        for s in np.linspace(0., 1., 22)[1:]
    ])

    pts = resample_polyline(np.vstack([pre, seg_out]), N_NODES).astype(np.float32)
    pts[:, :2] = np.clip(pts[:, :2], KNOT_POS_LO[:2] + 0.004, KNOT_POS_HI[:2] - 0.004)
    pts[z_clip_from:, 2] = np.maximum(pts[z_clip_from:, 2], SKIN_TOP + 0.002)
    return pts


def _make_dermal_suture_curve(
    center_xy: np.ndarray,
    p_rod_tip: np.ndarray,
    signed_turns: float,
    *,
    total_len: float = 0.195,
    p_tail_override: np.ndarray | None = None,
) -> np.ndarray:
    hx, hy = float(center_xy[0]), float(center_xy[1])
    p_tail = np.asarray(default(p_tail_override, [hx - 0.036, hy, SKIN_TOP + 0.0045]), dtype = np.float64)
    p_lt, p_lb, p_rb, p_rt = _dermal_bridge_waypoints(hx, hy)
    prefix = np.vstack([
        np.linspace(p_tail, p_lt, 10),
        np.linspace(p_lt, p_lb, 3)[1:],
        np.linspace(p_lb, p_rb, 7)[1:],
        np.linspace(p_rb, p_rt, 3)[1:],
    ])
    return _build_rod_helix(
        prefix, p_rod_tip, np.array([1., 0., 0.]), signed_turns,
        ax0 = 0.022, ax_step = 0.007, r_coil = 0.0080,
        total_len = total_len, bow_z = 0.12, amp_cap = 0.072, z_clip_from = 22,
    )


def _make_helical_rod_curve(
    p_tail: np.ndarray,
    p_anchor: np.ndarray,
    p_rod_tip: np.ndarray,
    signed_turns: float,
) -> tuple[np.ndarray, np.ndarray]:
    pts = _build_rod_helix(
        np.linspace(p_tail, p_anchor, 18), p_rod_tip, np.array([1., 0., 0.]), signed_turns,
        ax0 = 0.026, ax_step = 0.009, r_coil = 0.0080,
        total_len = 0.205, bow_z = -0.15, amp_cap = 0.066,
    )
    return pts, pts[N_NODES - 3].copy()


def _make_open_ring_curve(
    center: np.ndarray,
    R_ring: float,
    tip_signed_h: float,
    *,
    n_twists: float = 2.0,
) -> np.ndarray:
    c = np.asarray(center, dtype = np.float64)
    pts = [[c[0] - 0.050 + (0.050 - R_ring) * t, c[1], c[2]] for t in np.linspace(0., 1., 14, endpoint = False)]
    pts += [
        [c[0] + R_ring * math.cos(th), c[1] + R_ring * math.sin(th), c[2] + 0.0018 * math.sin(0.5 * (th - math.pi))]
        for th in np.linspace(math.pi, 3. * math.pi, 22, endpoint = False)
    ]

    n_tw = max(8, int(round(7 * abs(n_twists))) + 2)
    ang0, ang1 = 0.5 * math.pi - n_twists * math.pi, 0.5 * math.pi
    for k in range(n_tw):
        u = k / max(n_tw - 1, 1)
        ang = ang0 + u * (ang1 - ang0)
        pts.append([c[0] - R_ring - 0.015 * u, c[1] + 0.0046 * math.cos(ang), c[2] + 0.0046 * math.sin(ang)])

    p_last = np.array(pts[-1])
    if tip_signed_h >= 0.0:
        p_mid = np.array([c[0] + 0.002, c[1] + 0.002, c[2] + max(tip_signed_h, 0.012)])
        p_end = np.array([c[0] + 0.004, c[1] + 0.001, c[2] + tip_signed_h])
        segs = ((p_last, p_mid, 0.25, 5), (p_mid, p_end, 0.35, 4))
    else:
        p_over, p_in = np.array([c[0], c[1], c[2] + 0.012]), np.array([c[0], c[1], c[2]])
        p_end = np.array([c[0] + 0.002, c[1], c[2] + tip_signed_h])
        segs = ((p_last, p_over, 0.25, 4), (p_over, p_in, 0.33, 3), (p_in, p_end, 0.33, 4))

    for a, b, t0, ns in segs:
        pts.extend((1. - t) * a + t * b for t in np.linspace(t0, 1., ns))
    arr = resample_polyline(np.asarray(pts, dtype = np.float32), N_NODES)
    arr[:, 2] = np.maximum(arr[:, 2], SKIN_TOP + 0.002)
    return arr.astype(np.float32)


def _make_loose_entangled_curve(topo_name: str, *, scale: float, center: np.ndarray) -> np.ndarray:
    z_h = float(center[2])
    builders = {
        'overhand':        lambda: make_torus_2_q_curve(3, handed = +1, scale = scale * 0.72, z_height = z_h, tail_len = 0.032, n_pts = N_NODES),
        'overhand_left':   lambda: make_torus_2_q_curve(3, handed = -1, scale = scale * 0.72, z_height = z_h, tail_len = 0.032, n_pts = N_NODES),
        'double_overhand': lambda: make_torus_2_q_curve(5, handed = +1, scale = scale * 0.56, z_height = z_h, tail_len = 0.028, n_pts = N_NODES),
        'figure_eight':    lambda: make_figure_eight_curve(scale = scale * 0.68, z_height = z_h, tail_len = 0.032, n_pts = N_NODES),
        'square_knot':     lambda: make_connected_sum_curve([(1, +1), (1, -1)], scale = scale * 0.32, z_height = z_h, n_pts = N_NODES),
        'granny_knot':     lambda: make_connected_sum_curve([(1, +1), (1, +1)], scale = scale * 0.32, z_height = z_h, n_pts = N_NODES),
        'surgeons_knot':   lambda: make_connected_sum_curve([(2, +1), (1, -1)], scale = scale * 0.30, z_height = z_h, n_pts = N_NODES),
    }
    pts = np.asarray(builders.get(topo_name, builders['overhand'])(), dtype = np.float32)
    pts[:, :2] += center[:2] - pts[:, :2].mean(axis = 0)
    pts[:, 2] = np.maximum(pts[:, 2], SKIN_TOP + 0.002)
    return pts


def _make_random_free_curve(rng: np.random.Generator, center: np.ndarray) -> np.ndarray:
    t = np.linspace(-1., 1., N_NODES)
    x0 = 0.5 * float(rng.uniform(0.115, 0.165)) * t
    y0 = float(rng.uniform(-0.018, +0.018)) * np.sin(float(rng.uniform(0.5, 1.5)) * math.pi * t)
    z0 = float(rng.uniform(-0.006, +0.012)) * (1. - t * t)
    yaw = float(rng.uniform(-0.45, +0.45))
    c_y, s_y = math.cos(yaw), math.sin(yaw)
    pts = np.stack([
        c_y * x0 - s_y * y0 + center[0],
        s_y * x0 + c_y * y0 + center[1],
        np.maximum(z0 + center[2], SKIN_TOP + 0.0025),
    ], axis = -1).astype(np.float32)
    return resample_polyline(pts, N_NODES).astype(np.float32)


def _barrel_anchors(sh: np.ndarray, tjit: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    p_anc = _v3(+0.020, 0., Z0_WORK - 0.012) + sh
    p_tail = _v3(-0.028, 0., Z0_WORK + 0.002) + sh + default(tjit, np.zeros(3, np.float32))
    z_rod = float(max(p_anc[2] + 0.017, p_tail[2] + 0.003, Z0_WORK + 0.005))
    return p_tail, p_anc, _v3(-0.003, 0., z_rod) + sh


# per-skill atomic reset samplers

def _reset_grasp_reach(rng, w: float, sh: np.ndarray, dr: bool, _) -> FilamentResetState:
    center = _v3(0., 0., Z0_WORK) + sh
    pts = _make_random_free_curve(rng, center)
    na = int(rng.choice([2, 6, 12, 24, 38, 52, 58, 61]))
    nb = N_NODES - 1 - na
    ga = _clip_pos(pts[na] + rng.uniform([-0.026, -0.024, -0.008], [+0.026, +0.024, +0.022]).astype(np.float32), 0.008)

    grasp = np.array([-1, -1], dtype = np.int32)
    jl, jr = JAW_OPEN, JAW_OPEN
    if rng.random() < 0.5:
        p_r, grasp[1], jr = pts[nb].copy(), nb, JAW_CLOSED
    else:
        p_r = _clip_pos(pts[nb] + _v3(0.015, 0., 0.020), 0.006)

    if w <= 0.45:
        frac = w / 0.45
        p_l = (1. - frac) * _clip_pos(ga + unit(rng.normal(size = 3)).astype(np.float32) * 0.0135) + frac * pts[na]
        bump = np.exp(-((np.arange(N_NODES) - na) / 14.) ** 2).astype(np.float32)[:, None]
        pts = pts + (p_l - pts[na])[None] * bump
        pts[:, 2] = np.maximum(pts[:, 2], SKIN_TOP + 0.002)
        pts = resample_polyline(pts, N_NODES).astype(np.float32)
        p_l, grasp[0], jl = pts[na].copy(), na, JAW_CLOSED
        if grasp[1] >= 0:
            p_r = pts[nb].copy()
    else:
        off = unit(rng.normal(size = 3)).astype(np.float32)
        off[2] = abs(off[2]) * 0.8 + 0.2
        p_l = _clip_pos(pts[na] + off * (0.003 + 0.036 * ((w - 0.45) / 0.55)))

    mid = N_NODES // 2
    pinned = _pinned(mid) if (abs(mid - na) > 6 and abs(mid - nb) > 6) else _pinned()
    return FilamentResetState(
        pts, np.zeros_like(pts), _seg_lengths(pts), pinned,
        make_dvrk_ctrl(p_l, R_VERT, jl, p_r, R_VERT, jr),
        grasp, 'grasp_reach', na, nb, ga, pts[nb].copy(), -1,
    )


def _reset_wind(rng, w: float, sh: np.ndarray, dr: bool, sign_override: int | None) -> FilamentResetState:
    sign_t = int(default(sign_override, -1))
    mag_t = float(rng.uniform(0.85, 2.05)) if dr else float(rng.choice([1.0, 2.0]))
    p_tail, p_anc, p_rod = _barrel_anchors(sh)
    pts, p_l = _make_helical_rod_curve(p_tail, p_anc, p_rod, float(sign_t * max(0., (1. - w) * (mag_t + 0.02))))
    return FilamentResetState(
        pts, np.zeros_like(pts), _seg_lengths(pts), _pinned(2, 17),
        make_dvrk_ctrl(p_l, R_VERT, JAW_CLOSED, p_rod, R_TO_L, JAW_OPEN),
        np.array([N_NODES - 3, -1], dtype = np.int32), 'wind',
        int(rng.integers(0, N_NODES)) if dr else N_NODES - 3,
        int(rng.integers(0, N_NODES)) if dr else 2,
        _rand_pos(rng, dr, p_rod), _rand_pos(rng, dr, p_rod), -1, float(sign_t * mag_t),
    )


def _reset_skin_stitch(rng, w: float, _, dr: bool, __) -> FilamentResetState:
    hx, hy = float(_SKIN_XY[0]), float(_SKIN_XY[1])
    jit = _shift(rng, [-0.0015, -0.002, -0.001], [+0.0015, +0.002, +0.0015], dr)
    p_lp = _v3(hx - 0.036, hy - 0.012, SKIN_TOP + 0.028) + jit
    p_rp = _v3(hx + 0.028, hy + 0.008, SKIN_TOP + 0.028) + jit

    if w <= 0.45:
        phi = -260. if w <= 0.20 else float(-260. + 164. * ((w - 0.20) / 0.25))
        n_pos, n_mat = needle_arc_pose_l2r(phi, _SKIN_XY)
        if w <= 0.20:
            pull = 1. - w / 0.20
            n_pos = n_pos + _v3(0.017 * pull, 0., 0.013 * pull)
        p_l, R_l, jl, jr, h = p_lp, R_VERT, JAW_OPEN, JAW_CLOSED, 1
        p_r = (n_pos + n_mat @ L_GRASP_LOCAL).astype(np.float32)
        R_r = (n_mat @ _R_R_IN_N_HAND).astype(np.float32)
    else:
        in_handoff = w <= 0.60
        frac = ((w - 0.45) / 0.15) if in_handoff else ((w - 0.60) / 0.40)
        phi = -96. if in_handoff else float(-96. + 166. * frac)
        n_pos, n_mat = needle_arc_pose_l2r(phi, _SKIN_XY)
        if not in_handoff and frac > 0.75 and dr:
            n_pos = n_pos + _v3(float(jit[0]), float(jit[1]), abs(float(jit[2]))) * (frac - 0.75) * 1.5
        p_l = (n_pos + n_mat @ GRASP_LOCAL).astype(np.float32)
        R_l = (n_mat @ _R_L_IN_N_DRIVE).astype(np.float32)
        p_near_r = n_pos + n_mat @ L_GRASP_LOCAL + _v3(0.002, 0., 0.002)
        p_r = ((1. - frac) * p_near_r + frac * p_rp).astype(np.float32) if in_handoff else p_rp
        R_r, jl, jr, h = (n_mat @ _R_R_IN_N_HAND).astype(np.float32), JAW_CLOSED, JAW_OPEN, 0

    p_sw = (n_pos + n_mat @ SWAGE_LOCAL).astype(np.float32)
    z_s = SKIN_TOP + 0.0018
    tail = np.array([
        [hx - 0.026, hy + 0.028, z_s], [hx - 0.044, hy + 0.020, z_s],
        [hx - 0.044, hy + 0.004, z_s], [hx - 0.028, hy + 0.002, z_s],
    ], dtype = np.float32)
    p_lt, p_lb, p_rb, p_rt = (p.astype(np.float32) for p in _dermal_bridge_waypoints(hx, hy, z_bot = 0.0142))
    if phi <= -255.:
        raw = np.vstack([tail, p_lt, p_lb, p_rb, p_rt, p_sw])
    elif phi <= -135.:
        raw = np.vstack([tail, p_lt, p_lb, p_sw])
    else:
        raw = np.vstack([tail, _v3(hx - 0.022, hy + 0.016, max(z_s + 0.004, float(p_sw[2]))), p_sw])

    pts = resample_polyline(raw, N_NODES).astype(np.float32)
    pts[-1] = p_sw
    return FilamentResetState(
        pts, np.zeros_like(pts), _seg_lengths(pts), _pinned(N_NODES - 1),
        make_dvrk_ctrl(p_l, R_l, jl, p_r, R_r, jr),
        np.array([-1, -1], dtype = np.int32), 'skin_stitch', N_NODES - 1, 2,
        _v3(hx - HOLE_DX, hy, SKIN_TOP), _v3(hx + HOLE_DX, hy, SKIN_TOP),
        dermal_on = True, dermal_xy = _SKIN_XY.copy(), work_origin = _SKIN_ORIGIN.copy(),
        needle_on = True, needle_pos = n_pos, needle_mat = n_mat, needle_holder = h,
    )


def _reset_thread_through(rng, w: float, sh: np.ndarray, dr: bool, _) -> FilamentResetState:
    if int(rng.integers(0, 2)) == 0:
        sign_t, mag_t = int(rng.choice([-1, +1])), int(rng.choice([1, 2]))
        tjit = _shift(rng, [-0.005, -0.007, -0.016], [+0.005, +0.007, +0.004], dr)
        p_tail, p_anc, p_rod = _barrel_anchors(sh, tjit)
        pts, p_l = _make_helical_rod_curve(p_tail, p_anc, p_rod, float(sign_t * (mag_t + 0.28)))
        p_r = ((1. - w) * (pts[2] + _v3(0.0025, 0., 0.0005)) + w * p_rod).astype(np.float32)
        jr0 = float(0.18 + (JAW_OPEN - 0.18) * min(1., 4. * w))
        return FilamentResetState(
            pts, np.zeros_like(pts), _seg_lengths(pts), _pinned(2, 17),
            make_dvrk_ctrl(p_l, R_VERT, JAW_CLOSED, p_r, R_TO_L, jr0),
            np.array([N_NODES - 3, -1], dtype = np.int32), 'thread_through',
            int(rng.integers(0, N_NODES)) if dr else N_NODES - 3, 2,
            _rand_pos(rng, dr, p_l), _rand_pos(rng, dr, pts[2]), 0, float(sign_t * mag_t), aperture_mode = 0,
        )

    R_ring, n_tw = float(rng.uniform(0.013, 0.017)), int(rng.choice([1, 2]))
    eye_c = _v3(0., 0., SKIN_TOP + 0.026) + sh
    if w <= 0.30:
        frac = w / 0.30
        pts = _make_open_ring_curve(eye_c, R_ring, -0.013 + 0.003 * frac, n_twists = n_tw)
        p_l = pts[N_NODES - 2] + _v3(-0.002 - 0.008 * frac, 0., -0.001)
        p_r = pts[N_NODES - 2] + _v3(0., 0., 0.012 * (1. - frac))
        jl = JAW_CLOSED if frac < 0.35 else JAW_OPEN
        jr = JAW_OPEN if frac < 0.55 else JAW_CLOSED
        grasp = np.array([
            N_NODES - 2 if jl < 0. else -1,
            N_NODES - 2 if (jr < 0. and jl >= 0.) else -1,
        ], dtype = np.int32)
    else:
        frac = (w - 0.30) / 0.70
        pts = _make_open_ring_curve(eye_c, R_ring, -0.010 + 0.028 * frac, n_twists = n_tw)
        p_l = _v3(eye_c[0] - 0.006 - 0.014 * frac, eye_c[1], eye_c[2] - 0.014)
        p_r, jl, jr = pts[N_NODES - 2].copy(), JAW_OPEN, JAW_CLOSED
        grasp = np.array([-1, N_NODES - 2], dtype = np.int32)
    anchor = 14 + int(np.argmax(pts[14:36, 0]))
    return FilamentResetState(
        pts, np.zeros_like(pts), _seg_lengths(pts), _pinned(2, anchor),
        make_dvrk_ctrl(p_l, R_TO_R, jl, p_r, R_VERT, jr),
        grasp, 'thread_through', N_NODES - 2, 2, eye_c, eye_c.copy(), 0, 1.0, aperture_mode = 1,
    )


def _reset_tension_lock(rng, w: float, sh: np.ndarray, _, __) -> FilamentResetState:
    center = _v3(0., 0., Z0_WORK) + sh
    if rng.random() < 0.50:
        sign_t, mag_t = int(rng.choice([-1, +1])), int(rng.choice([1, 2]))
        tname = ('overhand_left' if sign_t > 0 else 'overhand') if mag_t == 1 else 'double_overhand'
        if w <= 0.35:
            pts = _make_loose_entangled_curve(tname, scale = 0.0072 + 0.0055 * (w / 0.35), center = center)
            na, nb = (2, N_NODES - 3) if pts[2, 0] <= pts[N_NODES - 3, 0] else (N_NODES - 3, 2)
            tgt_sp = max(0.076, min(0.094, float(np.linalg.norm(pts[nb] - pts[na])) + 0.006))
        else:
            pts, _ = _make_helical_rod_curve(*_barrel_anchors(sh), float(sign_t * (mag_t + 0.28)))
            na, nb, tgt_sp = N_NODES - 3, 2, 0.076
        R_r = R_TO_L
    else:
        tname = str(rng.choice(['overhand', 'overhand_left', 'double_overhand', 'figure_eight', 'square_knot']))
        pts = _make_loose_entangled_curve(tname, scale = 0.0072 + 0.0083 * w, center = center)
        na, nb = (2, N_NODES - 3) if pts[2, 0] <= pts[N_NODES - 3, 0] else (N_NODES - 3, 2)
        tgt_sp = max(0.078, min(0.096, float(np.linalg.norm(pts[nb] - pts[na])) + 0.006))
        R_r = R_VERT
    return FilamentResetState(
        pts, np.zeros_like(pts), _seg_lengths(pts), _pinned(),
        make_dvrk_ctrl(pts[na], R_VERT, JAW_CLOSED, pts[nb], R_r, JAW_CLOSED),
        np.array([na, nb], dtype = np.int32), 'tension_lock', na, nb,
        _v3(-0.058, center[1], center[2]), _v3(+0.058, center[1], center[2]), 0,
        target_spread = tgt_sp, target_topo = tname, min_det = int(TOPO_TARGETS[tname]['det']),
    )


_ATOMIC_RESETTERS = {
    'grasp_reach': _reset_grasp_reach,
    'wind': _reset_wind,
    'skin_stitch': _reset_skin_stitch,
    'thread_through': _reset_thread_through,
    'tension_lock': _reset_tension_lock,
}


def sample_atomic_reset_state(
    rng: np.random.Generator,
    w: float = 1.0,
    *,
    skill: str = 'grasp_reach',
    dr: bool = True,
    sign_override: int | None = None,
) -> FilamentResetState:
    sh = _shift(rng, [-0.008, -0.008, -0.002], [+0.008, +0.008, +0.004], dr)
    return _ATOMIC_RESETTERS[skill](rng, float(np.clip(w, 0., 1.)), sh, dr, sign_override)


def sample_compose_reset_state(
    rng: np.random.Generator,
    w: float = 1.0,
    *,
    target_topo: str = 'overhand',
    dr: bool = True,
) -> FilamentResetState:
    w_cl = float(np.clip(w, 0., 1.))
    spec = TOPO_TARGETS[target_topo]
    want_t = 2.0 if target_topo in ('double_overhand', 'surgeons_knot', 'skin_double_overhand') else 1.0
    sgn = +1.0 if spec['writhe_sign'] > 0 else -1.0

    if spec.get('dermal', False):
        sh = _shift(rng, [-0.003, -0.004, -0.001], [+0.003, +0.004, +0.002], dr)
        p_rod = _v3(float(_SKIN_XY[0]) - 0.013, float(_SKIN_XY[1]), float(_SKIN_ORIGIN[2]) + 0.005) + sh
        w_node = N_NODES - 3
        if w_cl <= 0.30:
            pts = _make_dermal_suture_curve(
                _SKIN_XY, p_rod, float(sgn * (want_t + 0.26)),
                p_tail_override = p_rod + _v3(-0.020, 0., -0.004),
            )
            p_r, jr, g_r = pts[2].copy(), JAW_CLOSED, 2
        elif w_cl <= 0.62:
            frac = (w_cl - 0.30) / 0.32
            pts = _make_dermal_suture_curve(_SKIN_XY, p_rod, float(sgn * (want_t + 0.26)))
            p_r = ((1. - frac) * (pts[2] + _v3(0.003, 0., 0.002)) + frac * p_rod).astype(np.float32)
            jr = JAW_CLOSED if frac < 0.08 else JAW_OPEN
            g_r = 2 if jr < 0. else -1
        else:
            frac = (w_cl - 0.62) / 0.38
            pts = _make_dermal_suture_curve(_SKIN_XY, p_rod, float(sgn * max(0., (1. - frac) * (want_t + 0.26))))
            p_r, jr, g_r = p_rod, JAW_OPEN, -1
        return FilamentResetState(
            pts, np.zeros_like(pts), _seg_lengths(pts), _pinned(),
            make_dvrk_ctrl(pts[w_node], R_VERT, JAW_CLOSED, p_r, R_TO_L, jr),
            np.array([w_node, g_r], dtype = np.int32), 'compose', w_node, 2,
            target_turns = float(sgn * want_t), target_spread = 0.102,
            target_topo = target_topo, min_det = int(spec['det']),
            dermal_on = True, dermal_xy = _SKIN_XY.copy(), work_origin = _SKIN_ORIGIN.copy(),
        )

    sh = _shift(rng, [-0.006, -0.006, -0.002], [+0.006, +0.006, +0.002], dr)
    center = _v3(0., 0., Z0_WORK) + sh

    if w_cl <= 0.28:
        pts = _make_loose_entangled_curve(target_topo, scale = 0.0072 + 0.0075 * (w_cl / 0.28), center = center)
        na, nb = (2, N_NODES - 3) if pts[2, 0] <= pts[N_NODES - 3, 0] else (N_NODES - 3, 2)
        tgt_sp = max(0.078, min(0.096, float(np.linalg.norm(pts[nb] - pts[na])) + 0.006))
        return FilamentResetState(
            pts, np.zeros_like(pts), _seg_lengths(pts), _pinned(),
            make_dvrk_ctrl(pts[na], R_VERT, JAW_CLOSED, pts[nb], R_VERT, JAW_CLOSED),
            np.array([na, nb], dtype = np.int32), 'compose', na, nb,
            target_spread = tgt_sp, target_topo = target_topo, min_det = int(spec['det']),
        )

    if target_topo == 'figure_eight':
        eye_c = _v3(0., 0., SKIN_TOP + 0.026) + sh
        R_ring = float(rng.uniform(0.014, 0.016)) if dr else 0.015
        if w_cl <= 0.56:
            frac = (w_cl - 0.28) / 0.28
            pts = _make_open_ring_curve(eye_c, R_ring, -0.012, n_twists = 2.0)
            p_l = pts[N_NODES - 2].copy()
            p_r = ((1. - frac) * pts[2] + frac * (eye_c + _v3(0., 0., 0.014))).astype(np.float32)
            jl, jr = JAW_CLOSED, (JAW_CLOSED if frac < 0.12 else JAW_OPEN)
            grasp = np.array([N_NODES - 2, 2 if jr < 0. else -1], dtype = np.int32)
            pinned = _pinned(2, 14 + int(np.argmax(pts[14:36, 0]))) if grasp[1] < 0 else _pinned()
        else:
            frac = (w_cl - 0.56) / 0.44
            pts = _make_open_ring_curve(eye_c, R_ring, -0.010 + 0.030 * frac, n_twists = max(0., 2. * (1. - frac)))
            p_l, p_r = _v3(eye_c[0] - 0.016, eye_c[1], eye_c[2] - 0.014), pts[N_NODES - 2].copy()
            jl, jr, grasp = JAW_OPEN, JAW_CLOSED, np.array([-1, N_NODES - 2], dtype = np.int32)
            pinned = _pinned(2, 14 + int(np.argmax(pts[14:36, 0])))
        return FilamentResetState(
            pts, np.zeros_like(pts), _seg_lengths(pts), pinned,
            make_dvrk_ctrl(p_l, R_TO_R, jl, p_r, R_VERT, jr),
            grasp, 'compose', N_NODES - 2, 2, eye_c, eye_c.copy(),
            aperture_mode = 1, target_spread = 0.098, target_topo = target_topo, min_det = 5,
        )

    p_tail, p_anc, p_rod = _barrel_anchors(sh)
    w_node = N_NODES - 3
    if w_cl <= 0.62:
        frac = (w_cl - 0.28) / 0.34
        pts, p_l = _make_helical_rod_curve(p_tail, p_anc, p_rod, float(sgn * (want_t + 0.28)))
        p_r = ((1. - frac) * (pts[2] + _v3(0.003, 0., 0.001)) + frac * p_rod).astype(np.float32)
        jr = JAW_CLOSED if frac < 0.10 else JAW_OPEN
        g_r = 2 if jr < 0. else -1
        pinned = _pinned(2, 17) if g_r < 0 else _pinned()
    else:
        frac = (w_cl - 0.62) / 0.38
        pts, p_l = _make_helical_rod_curve(p_tail, p_anc, p_rod, float(sgn * max(0., (1. - frac) * (want_t + 0.28))))
        p_r, jr, g_r, pinned = p_rod, JAW_OPEN, -1, _pinned(2, 17)
    return FilamentResetState(
        pts, np.zeros_like(pts), _seg_lengths(pts), pinned,
        make_dvrk_ctrl(p_l, R_VERT, JAW_CLOSED, p_r, R_TO_L, jr),
        np.array([w_node, g_r], dtype = np.int32), 'compose', w_node, 2,
        target_turns = float(sgn * want_t), target_spread = 0.098,
        target_topo = target_topo, min_det = int(spec['det']),
    )


# vectorized Metal GPU environment

class BimanualKnotEnv:
    OBS_DIM = OBS_DIM
    ACT_DIM = ACT_DIM

    def __init__(
        self,
        n_envs: int = 128,
        *,
        max_steps: int = 80,
        task: str = 'wind',
        config: KnotPhysicsConfig | None = None,
        exact_topo_check: bool = True,
        relax_on_reset: int = 3,
    ):
        assert task in ALL_TASKS, f'unknown task {task!r}, expected one of {ALL_TASKS}'
        self.n_envs = int(n_envs)
        self.max_steps = int(max_steps)
        self.task = task
        self.exact_topo_check = bool(exact_topo_check)
        self.relax_on_reset = int(relax_on_reset)
        self.cfg = default(config, default_knot_physics_config())

        W = self.n_envs
        self.sim = BatchedKnotPhysics(n_envs = W, config = self.cfg)
        self.ctrl = np.zeros((W, 16), dtype = np.float32)
        self.steps = np.zeros(W, dtype = np.int32)
        self.slot_idx = np.zeros(W, dtype = np.int32)
        self.ep_tunnels = np.zeros(W, dtype = np.int32)

        self.active_skill_id = np.full(W, SKILL_TO_ID.get(task, 0), dtype = np.int32)
        self.node_a = np.full(W, 50, dtype = np.int32)
        self.node_b = np.full(W, 2, dtype = np.int32)
        self.goal_a = np.zeros((W, 3), dtype = np.float32)
        self.goal_b = np.zeros((W, 3), dtype = np.float32)
        self.arm_mode = np.zeros(W, dtype = np.int32)
        self.target_turns = np.ones(W, dtype = np.float32)
        self.aperture_mode = np.zeros(W, dtype = np.int32)
        self.target_spread = np.full(W, 0.098, dtype = np.float32)
        self.target_topo = ['overhand'] * W
        self.min_det = np.full(W, 3, dtype = np.int32)

        self.dermal_on = np.zeros(W, dtype = bool)
        self.dermal_xy = np.tile(_SKIN_XY, (W, 1))
        self.work_origin = np.tile(_v3(0., 0., Z0_WORK), (W, 1))
        self.needle_on = np.zeros(W, dtype = bool)
        self.needle_pos = np.zeros((W, 3), dtype = np.float32)
        self.needle_mat = np.broadcast_to(np.eye(3, dtype = np.float32), (W, 3, 3)).copy()
        self.needle_holder = np.full(W, -1, dtype = np.int32)
        self.needle_rel_R = np.broadcast_to(np.eye(3, dtype = np.float32), (W, 3, 3)).copy()
        self.needle_rel_p = np.zeros((W, 3), dtype = np.float32)
        self.init_p_r = np.zeros((W, 3), dtype = np.float32)
        self.init_ez_r = np.tile(_v3(-1., 0., 0.), (W, 1))
        self.last_analysis: list[KnotAnalysis | None] = [None] * W
        self.last_geo: dict[str, np.ndarray] | None = None

    def _barrel_frames(self, sl = slice(None)) -> np.ndarray:
        c = self.ctrl[sl]
        return dvrk_endowrist_barrel_frames_batch(c[:, 0:6], c[:, 8:14], c[:, 6], c[:, 14], barrel_len = BARREL_LEN)

    def _lock_needle_grasp(self, i: int, holder: int):
        rcm, sl = (RCM_LEFT, slice(0, 6)) if holder == 0 else (RCM_RIGHT, slice(8, 14))
        p_j, R_j = dvrk_fk_batch(rcm, self.ctrl[i : i + 1, sl])
        self.needle_holder[i] = holder
        self.needle_rel_R[i] = R_j[0].T @ self.needle_mat[i]
        self.needle_rel_p[i] = R_j[0].T @ (self.needle_pos[i] - p_j[0])

    def _apply_reset_one(self, i: int, slot: int, st: FilamentResetState):
        self.slot_idx[i], self.steps[i], self.ep_tunnels[i] = int(slot), 0, 0
        self.ctrl[i] = st.ctrl.astype(np.float32)
        self.dermal_on[i] = bool(st.dermal_on)
        cxy = np.asarray(default(st.dermal_xy, _SKIN_XY), dtype = np.float32)
        self.dermal_xy[i] = cxy
        self.sim.set_dermal_tunnel(i, cxy, active = bool(st.dermal_on))
        self.work_origin[i] = np.asarray(default(st.work_origin, _SKIN_ORIGIN if st.dermal_on else _v3(0., 0., Z0_WORK)), dtype = np.float32)

        self.needle_on[i] = bool(st.needle_on)
        self.needle_pos[i] = np.asarray(default(st.needle_pos, np.zeros(3)), dtype = np.float32)
        self.needle_mat[i] = np.asarray(default(st.needle_mat, np.eye(3)), dtype = np.float32)
        self.needle_holder[i] = int(st.needle_holder)
        if st.needle_on and st.needle_holder in (0, 1):
            self._lock_needle_grasp(i, int(st.needle_holder))

        self.sim.set_suture(i, st.pos, pinned = st.pinned, vel = st.vel, rest_len = st.rest_len)
        self.sim.set_driver_frames(i, self._barrel_frames(slice(i, i + 1))[0], grasp = st.grasp.astype(np.int32))
        pr0, Rr0 = dvrk_fk_batch(RCM_RIGHT, self.ctrl[i : i + 1, 8:14])
        self.init_p_r[i], self.init_ez_r[i] = pr0[0], Rr0[0, :, 2]

        self.active_skill_id[i] = SKILL_TO_ID.get(st.skill, SKILL_TO_ID.get(self.task, 0))
        self.node_a[i] = int(np.clip(st.node_a, 0, N_NODES - 1))
        self.node_b[i] = int(np.clip(st.node_b, 0, N_NODES - 1))
        self.goal_a[i] = np.asarray(default(st.goal_a, np.zeros(3)), dtype = np.float32)
        self.goal_b[i] = np.asarray(default(st.goal_b, np.zeros(3)), dtype = np.float32)
        self.arm_mode[i] = int(st.arm_mode)
        self.target_turns[i] = float(st.target_turns)
        self.aperture_mode[i] = int(st.aperture_mode)
        self.target_spread[i] = float(st.target_spread)
        self.target_topo[i] = str(st.target_topo)
        self.min_det[i] = int(st.min_det)
        self.last_analysis[i] = None

    def reset_all(self, draw_fn: Callable[[], tuple[int, FilamentResetState]]) -> np.ndarray:
        for i in range(self.n_envs):
            self._apply_reset_one(i, *draw_fn())
        if self.relax_on_reset > 0:
            fr = self._barrel_frames()
            for _ in range(self.relax_on_reset):
                self.sim.step(fr)
            self.ep_tunnels[:] = 0
        return self.get_obs(self.geometry())

    def reset_indices(self, indices: np.ndarray, draw_fn: Callable[[], tuple[int, FilamentResetState]]):
        for i in indices:
            self._apply_reset_one(int(i), *draw_fn())

    def set_goal_commands(
        self,
        *,
        skill_id: np.ndarray,
        node_a: np.ndarray,
        node_b: np.ndarray,
        goal_a: np.ndarray,
        goal_b: np.ndarray,
        arm_mode: np.ndarray,
        target_turns: np.ndarray,
    ):
        self.active_skill_id = np.asarray(skill_id, dtype = np.int32)
        self.node_a = np.clip(np.asarray(node_a, dtype = np.int32), 0, N_NODES - 1)
        self.node_b = np.clip(np.asarray(node_b, dtype = np.int32), 0, N_NODES - 1)
        self.goal_a = np.asarray(goal_a, dtype = np.float32)
        self.goal_b = np.asarray(goal_b, dtype = np.float32)
        self.arm_mode = np.asarray(arm_mode, dtype = np.int32)
        self.target_turns = np.asarray(target_turns, dtype = np.float32)

    def geometry(self, *, task_override: str | None = None) -> dict[str, np.ndarray]:
        task = default(task_override, self.task)
        W, idx_w = self.n_envs, np.arange(self.n_envs)

        p_l, R_l = dvrk_fk_batch(RCM_LEFT, self.ctrl[:, 0:6])
        p_r, R_r = dvrk_fk_batch(RCM_RIGHT, self.ctrl[:, 8:14])
        jl = np.clip((self.ctrl[:, 6] - 0.02) / 0.42, 0., 1.).astype(np.float32)
        jr = np.clip((self.ctrl[:, 14] - 0.02) / 0.42, 0., 1.).astype(np.float32)
        g_l, g_r = self.sim.grasp[:, 0], self.sim.grasp[:, 1]

        wrap_l = shaft_wrap_count_batch(self.sim.pos, p_l - R_l[:, :, 2] * BARREL_LEN, p_l)
        wrap_r = shaft_wrap_count_batch(self.sim.pos, p_r - R_r[:, :, 2] * BARREL_LEN, p_r)
        p_na, p_nb = self.sim.pos[idx_w, self.node_a], self.sim.pos[idx_w, self.node_b]
        goal = np.zeros(W, dtype = bool)

        if task == 'grasp_reach':
            l_hit = (g_l >= 0) & (np.abs(g_l - self.node_a) <= 5) & (np.linalg.norm(p_l - self.goal_a, axis = -1) < 0.011)
            r_hit = (g_r >= 0) & (np.abs(g_r - self.node_b) <= 5) & (np.linalg.norm(p_r - self.goal_b, axis = -1) < 0.011)
            goal = np.where(self.arm_mode <= 0, l_hit, True) & np.where(self.arm_mode >= 0, r_hit, True) & (self.ep_tunnels == 0)

        elif task == 'wind':
            rel = p_l - p_r
            ax = -np.sum(rel * R_r[:, :, 2], axis = -1)
            rad = np.linalg.norm(rel + ax[:, None] * R_r[:, :, 2], axis = -1)
            sgn = np.where(self.target_turns >= 0., 1., -1.).astype(np.float32)
            barrel_steady = (
                (np.linalg.norm(p_r - self.init_p_r, axis = -1) <= 0.012)
                & (np.sum(R_r[:, :, 2] * self.init_ez_r, axis = -1) >= 0.90)
                & (g_r < 0)
            )
            goal = (
                (g_l >= 22) & barrel_steady
                & (sgn * wrap_r >= np.abs(self.target_turns) + 0.18)
                & (ax >= 0.002) & (ax <= 0.028) & (rad >= 0.004) & (rad <= 0.032)
                & (self.ep_tunnels == 0)
            )

        elif task == 'thread_through':
            sgn = np.where(self.target_turns >= 0., 1., -1.).astype(np.float32)
            ap_c, _, _, _ = loop_portal_metrics_batch(self.sim.pos, 14, 34, N_NODES - 2)
            rod_ok = (
                (self.aperture_mode == 0) & (g_l >= 22) & (g_r >= 0)
                & (np.abs(g_r - self.node_b) <= 2) & (sgn * wrap_r >= np.abs(self.target_turns) - 0.35)
            )
            loop_ok = (
                (self.aperture_mode == 1) & (g_l >= N_NODES - 8) & (g_r < 0) & (jr > 0.35)
                & (p_r[:, 2] > ap_c[:, 2] + 0.008) & (self.sim.pos[:, N_NODES - 2, 2] < ap_c[:, 2] - 0.006)
            )
            goal = (rod_ok | loop_ok) & (self.ep_tunnels == 0)

        elif task == 'skin_stitch':
            p_swage = self.needle_pos + np.einsum('wij,j->wi', self.needle_mat, SWAGE_LOCAL)
            goal = (
                (self.needle_holder == 1) & (jl > 0.35)
                & is_threaded_through_skin_batch(self.sim.pos, self.dermal_xy)
                & (p_swage[:, 0] >= self.dermal_xy[:, 0] + 0.028)
                & (p_swage[:, 2] >= SKIN_TOP + 0.015)
                & (self.ep_tunnels == 0)
            )

        elif task in ('tension_lock', 'compose'):
            spread = np.linalg.norm(p_r - p_l, axis = -1)
            both = (g_l >= 0) & (g_r >= 0) & (np.abs(g_l - g_r) >= 16)
            clear = (np.abs(wrap_l) <= 0.72) & (np.abs(wrap_r) <= 0.72)
            check = (self.steps == 0) | ((self.steps % 2) == 0) | (self.steps >= self.max_steps)
            cands = np.flatnonzero(both & clear & check & (spread >= self.target_spread) & (self.ep_tunnels == 0))
            if self.exact_topo_check:
                for i in cands:
                    r_lim = 0.020 if int(self.min_det[i]) >= 9 else 0.012
                    ka = classify_knot_fast(self.sim.pos[i], min_det = int(self.min_det[i]), max_radius = r_lim)
                    self.last_analysis[i] = ka
                    if task == 'compose':
                        ok_i = verify_topo_target(ka, self.target_topo[i], max_radius = r_lim)
                        in_skin = is_threaded_through_skin_batch(self.sim.pos[i], self.dermal_xy[i]) if self.dermal_on[i] else True
                        goal[i] = bool(ok_i and in_skin)
                    else:
                        goal[i] = (ka.alexander_det >= int(self.min_det[i])) and (ka.knot_radius <= r_lim)
            else:
                goal[cands] = True

        return dict(
            p_l = p_l, R_l = R_l, j_l = jl, p_r = p_r, R_r = R_r, j_r = jr,
            g_l = g_l, g_r = g_r, wrap_l = wrap_l, wrap_r = wrap_r,
            p_na = p_na, p_nb = p_nb, goal = goal,
        )

    def get_obs(self, geo: dict[str, np.ndarray] | None = None) -> np.ndarray:
        """Pure 104-dim physical + generic goal-command observation (zero verifier leaks)."""
        geo = default(geo, self.geometry())
        W, ref_o = self.n_envs, self.work_origin
        obs = np.zeros((W, OBS_DIM), dtype = np.float32)

        for off, p, R, j, g in (
            (0,  geo['p_l'], geo['R_l'], geo['j_l'], geo['g_l']),
            (12, geo['p_r'], geo['R_r'], geo['j_r'], geo['g_r']),
        ):
            obs[:, off : off + 3] = (p - ref_o) * 12.
            obs[:, off + 3 : off + 6] = R[:, :, 0]
            obs[:, off + 6 : off + 9] = R[:, :, 2]
            obs[:, off + 9] = j
            obs[:, off + 10] = (g >= 0).astype(np.float32)
            obs[:, off + 11] = np.where(g >= 0, g / float(N_SEGS), -1.)

        obs[:, 24:72] = ((self.sim.pos[:, SUB16, :] - ref_o[:, None, :]) * 12.).reshape(W, 48)
        obs[:, 72:75] = (self.sim.pos.mean(axis = 1) - ref_o) * 12.
        obs[:, 75:78] = self.sim.pos.std(axis = 1) * 15.

        obs[np.arange(W), 78 + np.clip(self.active_skill_id, 0, 3)] = 1.
        pa, pb = geo['p_na'], geo['p_nb']
        if np.any(self.needle_on):
            n_m = self.needle_on[:, None]
            pa = np.where(n_m, self.needle_pos + np.einsum('wij,j->wi', self.needle_mat, TIP_LOCAL), pa)
            pb = np.where(n_m, self.needle_pos + np.einsum('wij,j->wi', self.needle_mat, L_GRASP_LOCAL), pb)

        obs[:, 82:85], obs[:, 85:88] = (pa - ref_o) * 12., (pa - geo['p_l']) * 15.
        obs[:, 88:91], obs[:, 91:94] = (pb - ref_o) * 12., (pb - geo['p_r']) * 15.
        obs[:, 94:97], obs[:, 97:100] = (self.goal_a - geo['p_l']) * 15., (self.goal_b - geo['p_r']) * 15.

        obs[:, 100] = self.node_a / float(N_SEGS)
        obs[:, 101] = self.node_b / float(N_SEGS)
        obs[:, 102] = np.where(self.needle_on, self.needle_holder.astype(np.float32), self.target_turns)
        obs[:, 103] = self.steps.astype(np.float32) / float(max(self.max_steps, 1))
        return obs

    def _step_curved_needle(self, prev_ctrl: np.ndarray):
        """Rigid CT-1 needle kinematics with strict 33-point zero-gap dermal collision (zero rail bias)."""
        n_idx = np.flatnonzero(self.needle_on)
        if len(n_idx) == 0:
            return
        p_l, R_l = dvrk_fk_batch(RCM_LEFT, self.ctrl[:, 0:6])
        p_r, R_r = dvrk_fk_batch(RCM_RIGHT, self.ctrl[:, 8:14])
        p_l0, R_l0 = dvrk_fk_batch(RCM_LEFT, prev_ctrl[:, 0:6])
        p_r0, R_r0 = dvrk_fk_batch(RCM_RIGHT, prev_ctrl[:, 8:14])

        cand_pos, cand_mat = self.needle_pos.copy(), self.needle_mat.copy()
        for i in n_idx:
            h = int(self.needle_holder[i])
            if (h == 0 and self.ctrl[i, 6] > 0.40) or (h == 1 and self.ctrl[i, 14] > 0.40):
                self.needle_holder[i] = h = -1

            pts_w = self.needle_pos[i][None] + _NEEDLE_PTS33 @ self.needle_mat[i].T
            above = pts_w[:, 2] > SKIN_TOP + 0.002
            if np.any(above):
                if h in (-1, 0) and self.ctrl[i, 14] < 0.24:
                    if float(np.linalg.norm(pts_w[above] - p_r[i][None], axis = -1).min()) < 0.009:
                        self._lock_needle_grasp(i, 1)
                        h = 1
                elif h == -1 and self.ctrl[i, 6] < 0.24:
                    if float(np.linalg.norm(pts_w[above] - p_l[i][None], axis = -1).min()) < 0.009:
                        self._lock_needle_grasp(i, 0)
                        h = 0

            if h in (0, 1):
                pj, Rj = (p_l[i], R_l[i]) if h == 0 else (p_r[i], R_r[i])
                cand_mat[i] = Rj @ self.needle_rel_R[i]
                cand_pos[i] = pj + Rj @ self.needle_rel_p[i]

        ok = needle_collision_free_batch(cand_pos, cand_mat, self.dermal_xy)
        for i in n_idx:
            if ok[i]:
                self.needle_pos[i], self.needle_mat[i] = cand_pos[i], cand_mat[i]
            elif int(self.needle_holder[i]) in (0, 1):
                h = int(self.needle_holder[i])
                sl, rcm = (slice(0, 6), RCM_LEFT) if h == 0 else (slice(8, 14), RCM_RIGHT)
                p0, R0, p1, R1 = (p_l0[i], R_l0[i], p_l[i], R_l[i]) if h == 0 else (p_r0[i], R_r0[i], p_r[i], R_r[i])
                accepted = False
                for p_try, R_try in ((0.5 * (p0 + p1), R1), (p1, R0), (p0, R1), (0.5 * (p0 + p1), R0)):
                    R_n = R_try @ self.needle_rel_R[i]
                    p_n = p_try + R_try @ self.needle_rel_p[i]
                    if needle_collision_free_batch(p_n[None], R_n[None], self.dermal_xy[i : i + 1])[0]:
                        q_try = solve_dvrk_ik_batch(rcm, p_try[None], R_try[None])[0]
                        self.ctrl[i, sl] = np.clip(q_try, CTRL_LO[sl], CTRL_HI[sl])
                        self.needle_pos[i], self.needle_mat[i] = p_n, R_n
                        accepted = True
                        break
                if not accepted:
                    self.ctrl[i, sl] = prev_ctrl[i, sl]

            self.sim.pos[i, N_NODES - 1] = (self.needle_pos[i] + self.needle_mat[i] @ SWAGE_LOCAL).astype(np.float32)
            self.sim.vel[i, N_NODES - 1] = 0.0
            self.sim.inv_mass[i, N_NODES - 1] = 0.0

    def step(
        self,
        actions: np.ndarray,
        draw_fn: Callable[[], tuple[int, FilamentResetState]] | None = None,
        *,
        auto_reset: bool = True,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, bool]]]:
        prev_ctrl = self.ctrl.copy()
        self.ctrl = apply_knot_delta(self.ctrl, actions)
        if np.any(self.needle_on):
            self._step_curved_needle(prev_ctrl)

        _, _, grasp, tunnels = self.sim.step(self._barrel_frames())
        # release temporary tabletop tack pins only once both grippers physically hold the filament
        if self.task == 'compose':
            for i in np.flatnonzero((grasp[:, 0] >= 0) & (grasp[:, 1] >= 0) & (~self.needle_on)):
                self.sim.inv_mass[i, :] = self.sim.orig_inv_mass[i, :]

        self.ep_tunnels += np.where(self.steps > 0, tunnels, 0)
        self.steps += 1

        geo = self.geometry()
        self.last_geo = geo
        success = geo['goal']
        bad = ~np.all(np.isfinite(self.sim.pos), axis = (1, 2))
        dones = success | (self.steps >= self.max_steps) | bad
        rewards = (success & (~bad)).astype(np.float32)

        done_ids = np.flatnonzero(dones)
        completed = [(int(self.slot_idx[i]), bool(rewards[i] > 0.5)) for i in done_ids]
        if auto_reset and len(done_ids) > 0 and exists(draw_fn):
            self.reset_indices(done_ids, draw_fn)
            geo = self.geometry()

        return self.get_obs(geo), rewards, dones, completed

    def verify_post_release(
        self,
        world_idx: int = 0,
        settle_steps: int = 24,
        *,
        lift_z: float = 0.014,
        on_step: Callable[[int, np.ndarray, np.ndarray], None] | None = None,
    ) -> tuple[KnotAnalysis, int]:
        i = int(world_idx)
        self.sim.inv_mass[i, :] = self.sim.orig_inv_mass[i, :]
        p_l, R_l = dvrk_fk_batch(RCM_LEFT, self.ctrl[:, 0:6])
        p_r, R_r = dvrk_fk_batch(RCM_RIGHT, self.ctrl[:, 8:14])
        pl0, pr0 = p_l[i].copy(), p_r[i].copy()
        pl_t, pr_t = pl0.copy(), pr0.copy()
        pl_t[2] = min(float(KNOT_POS_HI[2]), float(pl0[2] + lift_z))
        pr_t[2] = min(float(KNOT_POS_HI[2]), float(pr0[2] + lift_z))

        for k in range(1, settle_steps + 1):
            a = k / settle_steps
            p_l[i] = (1. - a) * pl0 + a * pl_t
            p_r[i] = (1. - a) * pr0 + a * pr_t
            j_l, j_r = self.ctrl[:, 6].copy(), self.ctrl[:, 14].copy()
            j_l[i] = j_r[i] = JAW_OPEN
            self.ctrl = make_dvrk_ctrl(p_l, R_l, j_l, p_r, R_r, j_r)
            _, _, _, tn = self.sim.step(self._barrel_frames())
            self.ep_tunnels += tn
            if exists(on_step):
                on_step(k, self.ctrl[i], self.sim.pos[i])
        return classify_knot(self.sim.pos[i]), int(self.ep_tunnels[i])
