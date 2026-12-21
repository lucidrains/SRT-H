from __future__ import annotations

import math

import mujoco
import numpy as np
from mujoco_warp.mps.robot import BatchedEngine

from suture_warp.assets import (
    ARC_MID_LOCAL,
    ARC_R,
    BRIDGE_BOT_Z,
    CLEVIS_LEN,
    GRASP_LOCAL,
    GRASP_TAN_LOCAL,
    HOLE_COL_HALF,
    HOLE_DX,
    HOLE_L_POS,
    HOLE_R_POS,
    JAW_PINCH_Z,
    L_GRASP_DEG,
    L_GRASP_LOCAL,
    L_GRASP_TAN_LOCAL,
    NEEDLE_CENTER,
    NEEDLE_SKIN_R,
    R_GRASP_DEG,
    RCM_LEFT,
    RCM_RIGHT,
    SKIN_CENTER,
    SKIN_COL_NAMES,
    SKIN_TOP,
    SWAGE_LOCAL,
    TIP_DIR_LOCAL,
    TIP_LOCAL,
    TUNNEL_FLOOR_Z,
    build_suture_xml,
    default,
    unit,
)

# rotation & 2-stage articulated dVRK kinematics (scalar & fast vectorized NumPy matmul)

def rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1., 0., 0.], [0., c, -s], [0., s, c]], dtype = np.float64)

def rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0., s], [0., 1., 0.], [-s, 0., c]], dtype = np.float64)

def rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.], [s, c, 0.], [0., 0., 1.]], dtype = np.float64)

def batch_rot(axis: str, a: np.ndarray) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    R = np.zeros((a.shape[0], 3, 3), dtype = np.float32)

    if axis == 'x':
        R[:, 0, 0] = 1.
        R[:, 1, 1] = c
        R[:, 1, 2] = -s
        R[:, 2, 1] = s
        R[:, 2, 2] = c
    elif axis == 'y':
        R[:, 0, 0] = c
        R[:, 0, 2] = s
        R[:, 1, 1] = 1.
        R[:, 2, 0] = -s
        R[:, 2, 2] = c
    else:
        R[:, 0, 0] = c
        R[:, 0, 1] = -s
        R[:, 1, 0] = s
        R[:, 1, 1] = c
        R[:, 2, 2] = 1.

    return R

def batch_exp_so3(w: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues exponential map: (n, 3) -> (n, 3, 3)."""
    th = np.linalg.norm(w, axis = -1, keepdims = True)
    safe = np.maximum(th, 1e-8)
    k = w / safe
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]

    K = np.zeros((w.shape[0], 3, 3), dtype = np.float32)
    K[:, 0, 1] = -kz
    K[:, 0, 2] = ky
    K[:, 1, 0] = kz
    K[:, 1, 2] = -kx
    K[:, 2, 0] = -ky
    K[:, 2, 1] = kx
    K2 = K @ K

    sin_t = np.where(th > 1e-6, np.sin(th), th)[..., None]
    one_m_cos = np.where(th > 1e-6, 1. - np.cos(th), 0.5 * th * th)[..., None]
    return (np.eye(3, dtype = np.float32)[None] + sin_t * K + one_m_cos * K2).astype(np.float32)

def batch_quat_to_mat(q: np.ndarray) -> np.ndarray:
    """Vectorized unit quaternion (w, x, y, z) -> (n, 3, 3) rotation matrix (zero sign-flip ambiguity)."""
    w, x, y, z = q[:, 0], q[:, 1], q[:, 2], q[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    R = np.empty((q.shape[0], 3, 3), dtype = np.float32)
    R[:, 0, 0] = 1. - 2. * (yy + zz)
    R[:, 0, 1] = 2. * (xy - wz)
    R[:, 0, 2] = 2. * (xz + wy)
    R[:, 1, 0] = 2. * (xy + wz)
    R[:, 1, 1] = 1. - 2. * (xx + zz)
    R[:, 1, 2] = 2. * (yz - wx)
    R[:, 2, 0] = 2. * (xz - wy)
    R[:, 2, 1] = 2. * (yz + wx)
    R[:, 2, 2] = 1. - 2. * (xx + yy)
    return R

R_BASE = rot_x(math.pi)
R_BASE_F32 = R_BASE.astype(np.float32)
NYAW_NOMINAL = math.radians(90. - R_GRASP_DEG)  # aligns flat needle wire tangent exactly with jaw local X
R_N_IN_RJAW = rot_x(math.pi).T @ rot_z(NYAW_NOMINAL)

# Exact circular threading arc matched to HOLE_DX = 9.6 mm (0.0 mm lateral drift through both holes!)
DZ_PIVOT = math.sqrt(ARC_R ** 2 - HOLE_DX ** 2)
ARC_PIVOT = np.array([float(SKIN_CENTER[0]), 0., SKIN_TOP + DZ_PIVOT], dtype = np.float64)
NEEDLE_ORIGIN_LOCAL = np.array([-NEEDLE_CENTER[0], -NEEDLE_CENTER[1], 0.], dtype = np.float64)

# Canonical cannula-aligned Left Fenestrated Forceps grasp frame at handoff (phi = -108 deg)
L_JAW_THROAT_OFF = 0.0026  # seats distal needle wire squarely inside jaw pocket (jaw_z = 7.2 mm)
_R_n_href = rot_x(0.5 * math.pi) @ rot_z(math.radians(-108.))
_l_ang = math.radians(L_GRASP_DEG)
_ex_h = _R_n_href @ np.array([math.sin(_l_ang), -math.cos(_l_ang), 0.])
_shaft_h = np.array([0.65, 0.75, -0.10])
_ez_h = unit(_shaft_h - np.dot(_shaft_h, _ex_h) * _ex_h)
_ey_h = np.cross(_ez_h, _ex_h)
R_L_HAND_REF = np.column_stack([_ex_h, _ey_h, _ez_h])
R_L_IN_N = _R_n_href.T @ R_L_HAND_REF
R_L_STANDBY = R_L_HAND_REF.copy()

PHI_EXTRACT_DONE = -190.   # arc_mid_z ~ 27.4 mm, tip_z ~ 36.8 mm (1-15 steps from extraction goal)
PHI_HANDOFF = -108.        # tip_z ~ 27.3 mm (+8.3 mm above skin), l_grasp_z ~ 25.7 mm, r_grasp_z ~ 21.4 mm
PHI_THREAD_EXIT = -95.     # tip_z ~ 24.7 mm (+5.7 mm above skin, 0.3 mm shy of +6.0 mm thread goal)
PHI_POISE = 58.            # tip poised cleanly above Hole 1

def mat_to_quat(R: np.ndarray) -> np.ndarray:
    q = np.zeros(4, dtype = np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype = np.float64).reshape(-1))
    return q.astype(np.float32)

def quat_to_mat(q: np.ndarray) -> np.ndarray:
    m = np.zeros(9, dtype = np.float64)
    mujoco.mju_quat2Mat(m, np.asarray(q, dtype = np.float64))
    return m.reshape(3, 3)

def slerp_mat(R0: np.ndarray, R1: np.ndarray, alpha: float) -> np.ndarray:
    q0 = mat_to_quat(R0).astype(np.float64)
    q1 = mat_to_quat(R1).astype(np.float64)

    dot = float(np.dot(q0, q1))
    if dot < 0.:
        q1, dot = -q1, -dot

    dot = min(1., max(-1., dot))
    if dot > 0.9995:
        q = (1. - alpha) * q0 + alpha * q1
    else:
        th = math.acos(dot)
        q = (math.sin((1. - alpha) * th) * q0 + math.sin(alpha * th) * q1) / math.sin(th)

    return quat_to_mat(unit(q))

def quat_rot(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, u = q[..., 0:1], q[..., 1:4]
    t = 2. * np.cross(u, v)
    return v + w * t + np.cross(u, t)

def solve_dvrk_ik_batch(rcm: np.ndarray, pinch_w: np.ndarray, R_jaw_w: np.ndarray) -> np.ndarray:
    """Vectorized exact 2-stage Trocar-RCM IK: ((n, 3), (n, 3, 3)) -> (n, 6)."""
    rcm_f = rcm.astype(np.float32)[None]
    p_dist = pinch_w.astype(np.float32) - R_jaw_w[:, :, 2] * JAW_PINCH_Z
    R_clevis = R_jaw_w.astype(np.float32).copy()

    for _ in range(5):
        v_w = (p_dist - R_clevis[:, :, 2] * CLEVIS_LEN) - rcm_f
        v_loc = v_w @ R_BASE_F32  # R_BASE_F32 is diagonal & symmetric
        ins = np.linalg.norm(v_loc, axis = -1)
        u = v_loc / np.maximum(ins[:, None], 1e-8)

        pitch = np.arcsin(np.clip(-u[:, 1], -0.999, 0.999))
        yaw = np.arctan2(u[:, 0], u[:, 2])
        R_shaft = R_BASE_F32[None] @ batch_rot('y', yaw) @ batch_rot('x', pitch)

        R_rem = np.swapaxes(R_shaft, 1, 2) @ R_jaw_w
        wp = np.arcsin(np.clip(R_rem[:, 2, 1], -0.999, 0.999))
        roll = np.arctan2(-R_rem[:, 0, 1], R_rem[:, 1, 1])
        wy = np.arctan2(-R_rem[:, 2, 0], R_rem[:, 2, 2])
        R_clevis = R_shaft @ batch_rot('z', roll) @ batch_rot('x', wp)

    return np.stack([yaw, pitch, ins, roll, wp, wy], axis = -1).astype(np.float32)

def solve_dvrk_ik(rcm: np.ndarray, pinch_w: np.ndarray, R_jaw_w: np.ndarray) -> np.ndarray:
    return solve_dvrk_ik_batch(rcm, np.asarray(pinch_w, dtype = np.float32)[None], np.asarray(R_jaw_w, dtype = np.float32)[None])[0]

def dvrk_fk_batch(rcm: np.ndarray, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact 2-stage dVRK FK: (n, 6) -> (pinch_w (n, 3), R_jaw_w (n, 3, 3))."""
    R_shaft = R_BASE_F32[None] @ batch_rot('y', q6[:, 0]) @ batch_rot('x', q6[:, 1])
    R_prox = R_shaft @ batch_rot('z', q6[:, 3]) @ batch_rot('x', q6[:, 4])
    R_jaw = R_prox @ batch_rot('y', q6[:, 5])

    p_prox = rcm.astype(np.float32)[None] + R_shaft[:, :, 2] * q6[:, 2:3]
    p_pinch = p_prox + R_prox[:, :, 2] * CLEVIS_LEN + R_jaw[:, :, 2] * JAW_PINCH_Z
    return p_pinch.astype(np.float32), R_jaw.astype(np.float32)

def needle_pose_on_arc(phi_deg: float, pivot: np.ndarray = ARC_PIVOT) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Needle world pose (n_pos, R_n, r_grasp_w, l_pinch_w, R_l) along the circular Hole 1 -> wound -> Hole 2 arc."""
    R_n = rot_x(0.5 * math.pi) @ rot_z(math.radians(phi_deg))
    n_pos = pivot - R_n @ NEEDLE_ORIGIN_LOCAL
    r_grasp_w = n_pos + R_n @ GRASP_LOCAL.astype(np.float64)
    R_l = R_n @ R_L_IN_N
    l_pinch_w = n_pos + R_n @ L_GRASP_LOCAL.astype(np.float64) + R_l[:, 2] * L_JAW_THROAT_OFF
    return n_pos, R_n, r_grasp_w, l_pinch_w, R_l

# bimanual Cartesian EndoWrist control (symmetric surgical agility for both arms, zero gimbal lock)

CTRL_LO = np.array([-1.30, -1.30, 0.07, -3.05, -1.38, -1.38, -0.09, -0.09] * 2, dtype = np.float32)
CTRL_HI = np.array([+1.30, +1.30, 0.28, +3.05, +1.38, +1.38, +0.54, +0.54] * 2, dtype = np.float32)

L_POS_LO, L_POS_HI = np.array([-0.068, -0.048, 0.008], np.float32), np.array([0.020, 0.048, 0.082], np.float32)
R_POS_LO, R_POS_HI = np.array([-0.045, -0.048, 0.001], np.float32), np.array([0.078, 0.048, 0.082], np.float32)

L_POS_SCALE, L_ROT_SCALE, L_JAW_SCALE = 0.0048, 0.11, 0.22
R_POS_SCALE, R_ROT_SCALE, R_JAW_SCALE = 0.0048, 0.11, 0.22

def apply_bimanual_delta(ctrl: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Apply Cartesian EndoWrist deltas (left 7 + right 7) via exact 2-stage dVRK IK (zero gimbal lock)."""
    a = np.clip(np.asarray(actions, dtype = np.float32), -1., 1.)

    p_l, R_l = dvrk_fk_batch(RCM_LEFT, ctrl[:, 0:6])
    p_l = np.clip(p_l + a[:, 0:3] * L_POS_SCALE, L_POS_LO[None], L_POS_HI[None])
    R_l = batch_exp_so3(a[:, 3:6] * L_ROT_SCALE) @ R_l
    q_l6 = solve_dvrk_ik_batch(RCM_LEFT, p_l, R_l)
    j_l = np.clip(ctrl[:, 6] + a[:, 6] * L_JAW_SCALE, -0.09, 0.54)

    p_r, R_r = dvrk_fk_batch(RCM_RIGHT, ctrl[:, 8:14])
    p_r = np.clip(p_r + a[:, 7:10] * R_POS_SCALE, R_POS_LO[None], R_POS_HI[None])
    R_r = batch_exp_so3(a[:, 10:13] * R_ROT_SCALE) @ R_r
    q_r6 = solve_dvrk_ik_batch(RCM_RIGHT, p_r, R_r)
    j_r = np.clip(ctrl[:, 14] + a[:, 13] * R_JAW_SCALE, -0.09, 0.54)

    out = np.concatenate([q_l6, j_l[:, None], j_l[:, None], q_r6, j_r[:, None], j_r[:, None]], axis = -1)
    return np.clip(out, CTRL_LO[None], CTRL_HI[None]).astype(np.float32)

# wide unbiased DR & 7-stage bimanual SGS backtrack sampler

WOUND_DR_X = 0.005    # +-5 mm per-world wound pad x-translation
WOUND_DR_Y = 0.007    # +-7 mm per-world wound pad y-translation
NEEDLE_DR_X = 0.010   # +-10 mm tabletop spawn x (2x wider)
NEEDLE_DR_Y = 0.014   # +-14 mm tabletop spawn y (2x wider)
NEEDLE_DR_YAW = 0.65  # +-37.2 deg tabletop spawn yaw (5.4x wider, zero gripper pre-alignment!)

def sample_reset_state(
    rng: np.random.Generator,
    *,
    w: float = 1.,
    task: str = 'bimanual',
    wound_dr: bool = True,
    wide_dr: bool = True,
) -> tuple[np.ndarray, np.ndarray, tuple[bool, bool, bool, bool, bool, bool], np.ndarray]:
    """Smooth backtrack from near goal (w = 0) to unbiased wide-DR native tabletop pickup (w = 1).

    In `task == 'bimanual'`:
      [0.00, 0.16] Stage 1: Left Forceps curved pull-through extraction (Right released & retracted)
      [0.16, 0.28] Stage 2: Bimanual handoff (Right release <- dual grasp <- Left open <- Left approach)
      [0.28, 0.56] Stage 3: Right Driver two-hole curved threading arc (Hole 2 exit <- wound <- Hole 1)
      [0.56, 0.72] Stage 4: Right transport & orient held needle (poised <- lifted <- clamped)
      [0.72, 1.00] Stage 5: Unbiased native tabletop pickup (open <- hover + de-align R_r <- independent home)

    In `task == 'thread'`:
      [0.00, 0.42] Stage 1: Right Driver curved threading arc (near Hole 2 exit <- wound <- Hole 1)
      [0.42, 0.64] Stage 2: Right transport & orient held needle
      [0.64, 1.00] Stage 3: Unbiased native tabletop pickup
    """
    w = float(np.clip(w, 0., 1.))

    wx = float(rng.uniform(-WOUND_DR_X, WOUND_DR_X)) if wound_dr else 0.
    wy = float(rng.uniform(-WOUND_DR_Y, WOUND_DR_Y)) if wound_dr else 0.
    wound_off = np.array([wx, wy, 0.], dtype = np.float64)
    pivot_w = ARC_PIVOT + wound_off

    if wide_dr:
        nx = 0.041 + float(rng.uniform(-NEEDLE_DR_X, NEEDLE_DR_X))
        ny = 0.002 + float(rng.uniform(-NEEDLE_DR_Y, NEEDLE_DR_Y))
        d_nyaw = float(rng.uniform(-NEEDLE_DR_YAW, NEEDLE_DR_YAW))
        # Independent unbiased home pose & orientation (zero pre-alignment correlation with d_nyaw!)
        R_r_home = (
            rot_z(float(rng.uniform(-0.30, 0.30)))
            @ rot_x(math.pi + float(rng.uniform(-0.12, 0.12)))
            @ rot_y(float(rng.uniform(-0.12, 0.12)))
        )
        p_r_home = np.array([0.044, -0.014, 0.048]) + rng.uniform([-0.008, -0.010, -0.005], [0.008, 0.010, 0.005])
        p_l_home = np.array([-0.045 + wx, -0.014 + wy, 0.036]) + rng.uniform(-0.004, 0.004, size = 3) * (0.25 + 0.75 * w)
        R_l_home = rot_z(float(rng.uniform(-0.18, 0.18)) * (0.25 + 0.75 * w)) @ R_L_STANDBY
    else:
        nx = 0.040 + float(rng.uniform(-0.005, 0.005))
        ny = 0.002 + float(rng.uniform(-0.007, 0.007))
        d_nyaw = float(rng.uniform(-0.12, 0.12))
        R_r_home = rot_z(d_nyaw) @ rot_x(math.pi)
        p_r_home = np.array([0.044, -0.014, 0.048]) + rng.uniform([-0.004, -0.004, -0.0025], [0.004, 0.004, 0.0025])
        p_l_home = np.array([-0.045 + wx, -0.014 + wy, 0.036]) + rng.uniform(-0.0015, 0.0015, size = 3)
        R_l_home = R_L_STANDBY

    n_spawn = np.array([nx, ny, NEEDLE_SKIN_R + 0.0002], dtype = np.float64)
    R_n0 = rot_z(NYAW_NOMINAL + d_nyaw)
    gx, gy = (float(v) for v in (n_spawn + R_n0 @ GRASP_LOCAL.astype(np.float64))[:2])
    R_grasp = rot_z(d_nyaw) @ rot_x(math.pi)

    p_lift = np.array([gx, gy, 0.046])
    p_clamp = np.array([gx, gy, 0.0018])
    p_hover = np.array([gx, gy, 0.034])

    _, R_n_poise, p_r_poise, _, _ = needle_pose_on_arc(PHI_POISE, pivot = pivot_w)
    R_r_poise = R_n_poise @ R_N_IN_RJAW.T

    _, R_n_h, p_r_hand, _, _ = needle_pose_on_arc(PHI_HANDOFF, pivot = pivot_w)
    R_r_hand = R_n_h @ R_N_IN_RJAW.T
    p_r_ret = p_r_hand + np.array([0.020, -0.004, 0.018])

    over_1 = passed_1 = crossed = under_2 = exited_2 = handed_off = False

    if task == 'handoff':
        # Specialist Skill 2: Bimanual handoff & curved pull-through extraction under realistic exit-pose & wound DR
        w_ext, w_rel, w_open = 0.44, 0.62, 0.80
        # Match & exceed Skill 1's actual exit-pose variability (phi, xyz, needle yaw/tilt) as w increases
        dr_s = min(1., w / 0.80)
        phi_hand = rng.uniform(-112., -94.) if w > w_ext else PHI_HANDOFF
        jitter = rng.uniform([-0.0010, -0.0010, -0.0008], [0.0010, 0.0010, 0.0008]) * dr_s
        piv_h = pivot_w + jitter
        n_pos_h0, R_n_h0, p_r_h, p_l_h, R_l_h = needle_pose_on_arc(phi_hand, pivot = piv_h)
        if w > w_ext and wide_dr:
            # Rotate around the subterranean dermal mid-plane so the needle stays centered inside 2.4mm Hole 2
            c_rot = np.array([float(SKIN_CENTER[0]) + wx, wy, 0.0165], dtype = np.float64)
            R_pert = rot_z(float(rng.uniform(-0.12, 0.12)) * dr_s) @ rot_x(float(rng.uniform(-0.22, 0.22)) * dr_s)
            n_pos_h0 = c_rot + R_pert @ (n_pos_h0 - c_rot)
            R_n_h0 = R_pert @ R_n_h0
            p_r_h = n_pos_h0 + R_n_h0 @ GRASP_LOCAL.astype(np.float64)
            R_l_h = R_n_h0 @ R_L_IN_N
            p_l_h = n_pos_h0 + R_n_h0 @ L_GRASP_LOCAL.astype(np.float64) + R_l_h[:, 2] * L_JAW_THROAT_OFF
        R_r_h = R_n_h0 @ R_N_IN_RJAW.T
        p_r_ret_h = p_r_h + np.array([0.020, -0.004, 0.018])
        over_1 = passed_1 = crossed = under_2 = exited_2 = True

        if w <= w_ext:
            u = w / w_ext
            phi_deg = PHI_EXTRACT_DONE + u * (PHI_HANDOFF - PHI_EXTRACT_DONE) + float(rng.uniform(-1.5, 1.5))
            j_e = rng.uniform([-0.0004, -0.0004, -0.0003], [0.0004, 0.0004, 0.0003])
            n_pos, R_n, _, p_l, R_l = needle_pose_on_arc(phi_deg, pivot = pivot_w + j_e)
            n_quat = mat_to_quat(R_n)
            l_jaw_q, l_jaw_c = 0.015, float(-0.06 + rng.uniform(-0.02, 0.02))
            p_r = p_r_ret + rng.uniform(-0.003, 0.003, size = 3)
            R_r = R_r_hand
            r_jaw_q = r_jaw_c = 0.42
            handed_off = True
        elif w <= w_rel:
            u = (w - w_ext) / (w_rel - w_ext)
            n_pos, n_quat, R_r = n_pos_h0, mat_to_quat(R_n_h0), R_r_h
            p_l, R_l = p_l_h, R_l_h
            l_jaw_q, l_jaw_c = 0.015, -0.06
            p_r = (1. - u) * p_r_ret_h + u * p_r_h
            r_jaw_q = (1. - u) * 0.42 + u * 0.015
            r_jaw_c = (1. - u) * 0.42 + u * (-0.06)
            handed_off = (u < 0.5)
        elif w <= w_open:
            u = (w - w_rel) / (w_open - w_rel)
            n_pos, n_quat, R_r = n_pos_h0, mat_to_quat(R_n_h0), R_r_h
            p_r, r_jaw_q, r_jaw_c = p_r_h, 0.015, -0.06
            p_l = p_l_h - R_l_h[:, 2] * (0.004 * u)
            R_l = R_l_h
            l_jaw_q = 0.015 + u * 0.425
            l_jaw_c = -0.06 + u * 0.50
        else:
            u = (w - w_open) / (1. - w_open)
            n_pos, n_quat, R_r = n_pos_h0, mat_to_quat(R_n_h0), R_r_h
            p_r, r_jaw_q, r_jaw_c = p_r_h, 0.015, -0.06
            p_l_pre = p_l_h - R_l_h[:, 2] * 0.004
            p_l = (1. - u) * p_l_pre + u * p_l_home
            R_l = slerp_mat(R_l_h, R_l_home, u)
            l_jaw_q = l_jaw_c = 0.44

        q_l6 = solve_dvrk_ik(RCM_LEFT, p_l, R_l)
        q_r6 = solve_dvrk_ik(RCM_RIGHT, p_r, R_r)
        qpos = np.concatenate([q_l6, [max(-0.02, l_jaw_q)] * 2, q_r6, [max(-0.02, r_jaw_q)] * 2, n_pos.astype(np.float32), n_quat]).astype(np.float32)
        ctrl = np.clip(np.concatenate([q_l6, [l_jaw_c, l_jaw_c], q_r6, [r_jaw_c, r_jaw_c]]).astype(np.float32), CTRL_LO, CTRL_HI)
        return qpos, ctrl, (over_1, passed_1, crossed, under_2, exited_2, handed_off), wound_off.astype(np.float32)

    if task == 'bimanual':
        w_ext, w_hand, w_arc, w_trans = 0.16, 0.28, 0.56, 0.72
    else:
        w_ext, w_hand, w_arc, w_trans = -1., -1., 0.42, 0.64

    if task == 'bimanual' and w <= w_ext:
        u = w / w_ext
        phi_deg = PHI_EXTRACT_DONE + u * (PHI_HANDOFF - PHI_EXTRACT_DONE) + float(rng.uniform(-1.5, 1.5))
        jitter = rng.uniform([-0.0003, -0.0003, -0.0002], [0.0003, 0.0003, 0.0002])
        n_pos, R_n, _, p_l, R_l = needle_pose_on_arc(phi_deg, pivot = pivot_w + jitter)
        n_quat = mat_to_quat(R_n)
        l_jaw_q, l_jaw_c = 0.015, float(-0.06 + rng.uniform(-0.02, 0.02))
        p_r = p_r_ret + rng.uniform(-0.003, 0.003, size = 3)
        R_r = R_r_hand
        r_jaw_q = r_jaw_c = 0.42
        over_1 = passed_1 = crossed = under_2 = exited_2 = handed_off = True

    elif task == 'bimanual' and w <= w_hand:
        jitter = rng.uniform([-0.0002, -0.0002, -0.0002], [0.0002, 0.0002, 0.0002])
        n_pos, R_n, p_r_h, p_l_h, R_l_h = needle_pose_on_arc(PHI_HANDOFF + float(rng.uniform(-1.0, 1.0)), pivot = pivot_w + jitter)
        n_quat = mat_to_quat(R_n)
        R_r = R_n @ R_N_IN_RJAW.T
        over_1 = passed_1 = crossed = under_2 = exited_2 = True

        span = w_hand - w_ext
        s_rel = w_ext + span / 3.
        s_open = w_ext + 2. * span / 3.

        if w <= s_rel:
            u = (w - w_ext) / (s_rel - w_ext)
            p_l, R_l = p_l_h, R_l_h
            l_jaw_q, l_jaw_c = 0.015, -0.06
            p_r = (1. - u) * p_r_ret + u * p_r_h
            r_jaw_q = (1. - u) * 0.42 + u * 0.015
            r_jaw_c = (1. - u) * 0.42 + u * (-0.06)
            handed_off = (u < 0.5)
        elif w <= s_open:
            u = (w - s_rel) / (s_open - s_rel)
            p_r, r_jaw_q, r_jaw_c = p_r_h, 0.015, -0.06
            p_l = p_l_h - R_l_h[:, 2] * (0.0035 * u)
            R_l = R_l_h
            l_jaw_q = 0.015 + u * 0.425
            l_jaw_c = -0.06 + u * 0.50
        else:
            u = (w - s_open) / (w_hand - s_open)
            p_r, r_jaw_q, r_jaw_c = p_r_h, 0.015, -0.06
            p_l_pre = p_l_h - R_l_h[:, 2] * 0.0035
            p_l = (1. - u) * p_l_pre + u * p_l_home
            R_l = slerp_mat(R_l_h, R_l_home, u)
            l_jaw_q = l_jaw_c = 0.44

    elif w <= w_arc:
        w0 = w_hand if task == 'bimanual' else 0.
        phi0 = PHI_HANDOFF if task == 'bimanual' else PHI_THREAD_EXIT
        u = (w - w0) / max(w_arc - w0, 1e-6)
        phi_deg = phi0 + u * (PHI_POISE - phi0) + float(rng.uniform(-1.5, 1.5))
        jitter = rng.uniform([-0.0003, -0.0003, -0.0002], [0.0003, 0.0003, 0.0002])
        n_pos, R_n, p_r, _, _ = needle_pose_on_arc(phi_deg, pivot = pivot_w + jitter)
        R_r = R_n @ R_N_IN_RJAW.T
        r_jaw_q, r_jaw_c = 0.015, float(-0.06 + rng.uniform(-0.02, 0.02))
        n_quat = mat_to_quat(R_n)
        p_l, R_l = p_l_home, R_l_home
        l_jaw_q = l_jaw_c = 0.44

        over_1 = phi_deg <= 50.
        passed_1 = phi_deg <= 26.
        crossed = phi_deg <= -20.
        under_2 = phi_deg <= -54.
        exited_2 = phi_deg <= -84.

    elif w <= w_trans:
        p_l, R_l, l_jaw_q, l_jaw_c = p_l_home, R_l_home, 0.44, 0.44
        mid_t = 0.5 * (w_arc + w_trans)
        if w <= mid_t:
            u = (w - w_arc) / (mid_t - w_arc)
            p_r = (1. - u) * p_r_poise + u * p_lift
            R_r = slerp_mat(R_r_poise, R_grasp, u)
        else:
            u = (w - mid_t) / (w_trans - mid_t)
            p_r = (1. - u) * p_lift + u * p_clamp
            R_r = R_grasp

        r_jaw_q, r_jaw_c = 0.015, float(-0.06 + rng.uniform(-0.02, 0.02))
        R_n = R_r @ R_N_IN_RJAW
        n_pos = p_r - R_n @ GRASP_LOCAL.astype(np.float64)
        n_pos[2] = max(float(n_pos[2]), NEEDLE_SKIN_R + 0.0002)
        n_quat = mat_to_quat(R_n)

    else:
        p_l, R_l, l_jaw_q, l_jaw_c = p_l_home, R_l_home, 0.44, 0.44
        n_pos, n_quat = n_spawn, mat_to_quat(R_n0)
        rem = 1. - w_trans
        w_open = w_trans + 0.28 * rem
        w_hov = w_trans + 0.64 * rem

        if w <= w_open:
            u = (w - w_trans) / (w_open - w_trans)
            p_r = p_clamp + np.array([rng.uniform(-0.0008, 0.0008), rng.uniform(-0.0008, 0.0008), 0.]) * u
            R_r = R_grasp
            r_jaw_q = 0.015 + u * 0.385
            r_jaw_c = -0.06 + u * 0.46
        elif w <= w_hov:
            u = (w - w_open) / (w_hov - w_open)
            p_r = (1. - u) * p_clamp + u * p_hover + np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), 0.]) * u
            R_r = slerp_mat(R_grasp, R_r_home, u)
            r_jaw_q = r_jaw_c = 0.40
        else:
            u = (w - w_hov) / (1. - w_hov)
            p_r = (1. - u) * p_hover + u * p_r_home
            R_r = R_r_home
            r_jaw_q = r_jaw_c = 0.40

    q_l6 = solve_dvrk_ik(RCM_LEFT, p_l, R_l)
    q_r6 = solve_dvrk_ik(RCM_RIGHT, p_r, R_r)
    qpos = np.concatenate([q_l6, [max(-0.02, l_jaw_q)] * 2, q_r6, [max(-0.02, r_jaw_q)] * 2, n_pos.astype(np.float32), n_quat]).astype(np.float32)
    ctrl = np.clip(np.concatenate([q_l6, [l_jaw_c, l_jaw_c], q_r6, [r_jaw_c, r_jaw_c]]).astype(np.float32), CTRL_LO, CTRL_HI)
    return qpos, ctrl, (over_1, passed_1, crossed, under_2, exited_2, handed_off), wound_off.astype(np.float32)

# world-batched Metal GPU bimanual two-hole suturing & handoff environment

class BimanualSutureEnv:
    OBS_DIM = 118
    ACT_DIM = 14

    def __init__(
        self,
        n_envs: int = 256,
        max_steps: int = 180,
        substeps: int = 5,
        hole_half: float = HOLE_COL_HALF,
        task: str = 'bimanual',
    ):
        assert task in ('bimanual', 'thread', 'handoff'), f'unknown task {task!r}'
        self.n_envs = int(n_envs)
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)
        self.hole_half = float(hole_half)
        self.task = task

        self.mjm = mujoco.MjModel.from_xml_string(build_suture_xml(visual = False, hole_half = self.hole_half))
        self.eng = BatchedEngine(self.mjm, nworld = self.n_envs)

        # Per-world anatomical wound translation tables (zero-overhead Metal GPU DR via set_world_tables!)
        self.skin_gids = np.array([mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, n) for n in SKIN_COL_NAMES], dtype = np.int32)
        self.base_geom_pos = np.asarray(self.mjm.geom_pos, dtype = np.float32).copy()
        self.geom_pos_worlds = np.broadcast_to(self.base_geom_pos[None], (self.n_envs, self.mjm.ngeom, 3)).copy()
        self.wound_off = np.zeros((self.n_envs, 3), dtype = np.float32)
        self.hole_r_pos = np.broadcast_to(HOLE_R_POS[None], (self.n_envs, 3)).copy()
        self.hole_l_pos = np.broadcast_to(HOLE_L_POS[None], (self.n_envs, 3)).copy()
        self.skin_center = np.broadcast_to(SKIN_CENTER[None], (self.n_envs, 3)).copy()

        self.qpos = np.tile(np.asarray(self.mjm.qpos0, dtype = np.float32), (self.n_envs, 1))
        self.qvel = np.zeros((self.n_envs, self.mjm.nv), dtype = np.float32)
        self.ctrl = np.zeros((self.n_envs, self.mjm.nu), dtype = np.float32)

        self.step_count = np.zeros(self.n_envs, dtype = np.int32)
        self.env_indices = np.zeros(self.n_envs, dtype = np.int32)
        self.ep_success = np.zeros(self.n_envs, dtype = bool)

        # Sequential bimanual threading + handoff progress (zero intermediate reward; pure binary sparse at final goal!)
        self.over_hole_1 = np.zeros(self.n_envs, dtype = bool)
        self.passed_hole_1 = np.zeros(self.n_envs, dtype = bool)
        self.crossed_wound = np.zeros(self.n_envs, dtype = bool)
        self.under_hole_2 = np.zeros(self.n_envs, dtype = bool)
        self.exited_hole_2 = np.zeros(self.n_envs, dtype = bool)
        self.handed_off = np.zeros(self.n_envs, dtype = bool)

        # Per-episode reached milestone counters for diagnostic funnel logging
        self.ep_r_held = np.zeros(self.n_envs, dtype = bool)
        self.ep_hole1 = np.zeros(self.n_envs, dtype = bool)
        self.ep_wound = np.zeros(self.n_envs, dtype = bool)
        self.ep_exit2 = np.zeros(self.n_envs, dtype = bool)
        self.ep_handoff = np.zeros(self.n_envs, dtype = bool)

        self._verify_fk()

    def _verify_fk(self):
        mjd = mujoco.MjData(self.mjm)
        q_chk, _, _, _ = sample_reset_state(np.random.default_rng(0), w = 0., task = self.task, wound_dr = False)
        mjd.qpos[:] = q_chk
        mujoco.mj_forward(self.mjm, mjd)

        for p, rcm, sl in (('l', RCM_LEFT, slice(0, 6)), ('r', RCM_RIGHT, slice(8, 14))):
            p_fk, R_fk = dvrk_fk_batch(rcm, q_chk[None, sl])
            wid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_BODY, f'{p}_wrist')
            R_mj = mjd.xmat[wid].reshape(3, 3)
            p_mj = mjd.xpos[wid] + R_mj @ np.array([0., 0., JAW_PINCH_Z])
            assert float(np.max(np.abs(p_fk[0] - p_mj))) < 2e-5
            assert float(np.max(np.abs(R_fk[0] - R_mj))) < 2e-5

    def geometry(self, qpos: np.ndarray, *, update_progress: bool = False) -> dict[str, np.ndarray]:
        l_pinch, R_l = dvrk_fk_batch(RCM_LEFT, qpos[:, 0:6])
        r_pinch, R_r = dvrk_fk_batch(RCM_RIGHT, qpos[:, 8:14])
        l_throat = l_pinch - R_l[:, :, 2] * L_JAW_THROAT_OFF

        n_pos, n_quat = qpos[:, 16:19], qpos[:, 19:23]
        n_norm = np.linalg.norm(n_quat, axis = -1, keepdims = True)
        n_quat = np.where(n_norm > 1e-6, n_quat / np.maximum(n_norm, 1e-6), np.array([1., 0., 0., 0.], np.float32))
        R_n = batch_quat_to_mat(n_quat)

        grasp_w = n_pos + quat_rot(n_quat, GRASP_LOCAL[None])
        grasp_tan = quat_rot(n_quat, GRASP_TAN_LOCAL[None])
        l_grasp_w = n_pos + quat_rot(n_quat, L_GRASP_LOCAL[None])
        l_grasp_tan = quat_rot(n_quat, L_GRASP_TAN_LOCAL[None])
        tip_w = n_pos + quat_rot(n_quat, TIP_LOCAL[None])
        tip_dir = quat_rot(n_quat, TIP_DIR_LOCAL[None])
        arc_mid_w = n_pos + quat_rot(n_quat, ARC_MID_LOCAL[None])
        swage_w = n_pos + quat_rot(n_quat, SWAGE_LOCAL[None])

        hold_d = np.linalg.norm(r_pinch - grasp_w, axis = -1).astype(np.float32)
        l_hold_d = np.linalg.norm(l_throat - l_grasp_w, axis = -1).astype(np.float32)

        r_jaw_q = (0.5 * (qpos[:, 14] + qpos[:, 15])).astype(np.float32)
        r_jaw_c = (0.5 * (self.ctrl[:, 14] + self.ctrl[:, 15])).astype(np.float32)
        l_jaw_q = (0.5 * (qpos[:, 6] + qpos[:, 7])).astype(np.float32)
        l_jaw_c = (0.5 * (self.ctrl[:, 6] + self.ctrl[:, 7])).astype(np.float32)

        # Fixed: check r_pinch_z > 4.5 mm above table (eliminates the old 20.0 mm invisible kill plane during Hole 2 exit!)
        r_held = (hold_d < 0.011) & (r_jaw_q < 0.14) & (r_jaw_c < 0.08) & (r_pinch[:, 2] > 0.0045)
        l_held = (l_hold_d < 0.011) & (l_jaw_q < 0.14) & (l_jaw_c < 0.08) & (l_pinch[:, 2] > SKIN_TOP - 0.001)
        r_released = (~r_held) & (r_jaw_q > 0.12)

        d_hole_1 = np.hypot(tip_w[:, 0] - self.hole_r_pos[:, 0], tip_w[:, 1] - self.hole_r_pos[:, 1]).astype(np.float32)
        d_hole_2 = np.hypot(tip_w[:, 0] - self.hole_l_pos[:, 0], tip_w[:, 1] - self.hole_l_pos[:, 1]).astype(np.float32)

        hw = self.hole_half

        if update_progress:
            # Milestone 1: approach Hole 1 from above, then thread tip deep into Hole 1 tunnel
            self.over_hole_1 |= r_held & (d_hole_1 < hw + 0.0022) & (tip_w[:, 2] >= SKIN_TOP - 0.0015)
            in_hole_1 = (
                (d_hole_1 < hw + 0.0012)
                & (tip_w[:, 2] <= BRIDGE_BOT_Z + 0.0004)
                & (tip_w[:, 2] >= TUNNEL_FLOOR_Z - 0.001)
                & (tip_dir[:, 2] < 0.15)
            )
            self.passed_hole_1 |= r_held & self.over_hole_1 & in_hole_1

            # Milestone 2: stay DEEP underneath both dermal bridges across the wound cleft into the left lip
            in_wound = (
                (tip_w[:, 0] <= self.skin_center[:, 0] - 0.0015)
                & (tip_w[:, 0] >= self.hole_l_pos[:, 0] - 0.0020)
                & (np.abs(tip_w[:, 1] - self.skin_center[:, 1]) < hw + 0.0012)
                & (tip_w[:, 2] <= BRIDGE_BOT_Z + 0.0004)
                & (tip_w[:, 2] >= TUNNEL_FLOOR_Z - 0.001)
            )
            self.crossed_wound |= r_held & self.passed_hole_1 & in_wound

            # Milestone 3: reach directly UNDERNEATH Hole 2 from below (forbids flying over left lip)
            in_hole_2_sub = (
                (d_hole_2 < hw + 0.0012)
                & (tip_w[:, 2] <= SKIN_TOP - 0.0015)
                & (tip_w[:, 2] >= TUNNEL_FLOOR_Z - 0.001)
            )
            self.under_hole_2 |= r_held & self.crossed_wound & in_hole_2_sub

            # Milestone 4: tip emerges cleanly +6.0 mm upward out of Hole 2 FROM BELOW (visibly clear for handoff!)
            exit_now = (
                r_held
                & self.passed_hole_1
                & self.crossed_wound
                & self.under_hole_2
                & (d_hole_2 < hw + 0.0018)
                & (tip_w[:, 2] >= SKIN_TOP + 0.0060)
                & (tip_dir[:, 2] > 0.45)
            )
            self.exited_hole_2 |= exit_now

            # Cancel subterranean progress if needle pulls back above skin before reaching Hole 2 from below
            pulled_out = (tip_w[:, 2] > SKIN_TOP + 0.0005) & (~self.under_hole_2)
            either_held = r_held | l_held
            pre_exit_keep = (~pulled_out) & (r_held | (self.exited_hole_2 & either_held))

            self.passed_hole_1 &= pre_exit_keep
            self.crossed_wound &= pre_exit_keep
            self.under_hole_2 &= r_held | (self.exited_hole_2 & either_held)
            self.over_hole_1 &= r_held | self.exited_hole_2 | (~self.passed_hole_1)
            self.exited_hole_2 &= either_held

            # Milestone 5 (bimanual handoff): Left Forceps grasps emerging distal needle & Right Driver releases!
            self.handed_off |= self.exited_hole_2 & l_held & r_released
            self.handed_off &= l_held

            # Diagnostic funnel trackers
            self.ep_r_held |= r_held
            self.ep_hole1 |= self.passed_hole_1
            self.ep_wound |= self.crossed_wound
            self.ep_exit2 |= self.exited_hole_2
            self.ep_handoff |= self.handed_off

        if self.task in ('bimanual', 'handoff'):
            # Final pure binary sparse goal: Left Forceps cleanly extracts needle up/out of Hole 2 after handoff!
            goal = (
                l_held
                & r_released
                & self.exited_hole_2
                & self.handed_off
                & (arc_mid_w[:, 2] >= SKIN_TOP + 0.0095)
                & (tip_w[:, 2] >= SKIN_TOP + 0.0135)
            )
        else:
            # Thread-only binary sparse goal: tip emerges cleanly +6.0 mm upward straight out of Hole 2!
            goal = (
                r_held
                & self.passed_hole_1
                & self.crossed_wound
                & self.under_hole_2
                & (d_hole_2 < hw + 0.0018)
                & (tip_w[:, 2] >= SKIN_TOP + 0.0060)
                & (tip_dir[:, 2] > 0.45)
            )

        return dict(
            l_pinch = l_pinch,
            l_throat = l_throat,
            R_l = R_l,
            r_pinch = r_pinch,
            R_r = R_r,
            n_pos = n_pos,
            n_quat = n_quat,
            R_n = R_n,
            grasp_w = grasp_w,
            grasp_tan = grasp_tan,
            l_grasp_w = l_grasp_w,
            l_grasp_tan = l_grasp_tan,
            tip_w = tip_w,
            tip_dir = tip_dir,
            arc_mid_w = arc_mid_w,
            swage_w = swage_w,
            hold_d = hold_d,
            l_hold_d = l_hold_d,
            d_hole_1 = d_hole_1,
            d_hole_2 = d_hole_2,
            held = r_held,
            r_held = r_held,
            l_held = l_held,
            over_hole_1 = self.over_hole_1.copy(),
            passed_hole_1 = self.passed_hole_1.copy(),
            crossed_wound = self.crossed_wound.copy(),
            under_hole_2 = self.under_hole_2.copy(),
            exited_hole_2 = self.exited_hole_2.copy(),
            handed_off = self.handed_off.copy(),
            threaded = goal,
        )

    def get_obs(self, geo: dict[str, np.ndarray] | None = None) -> np.ndarray:
        geo = default(geo, self.geometry(self.qpos, update_progress = False))

        q_l7 = np.concatenate([self.qpos[:, 0:6], self.qpos[:, 6:7]], axis = -1)
        v_l7 = np.clip(np.concatenate([self.qvel[:, 0:6], self.qvel[:, 6:7]], axis = -1), -8., 8.) * 0.2
        q_r7 = np.concatenate([self.qpos[:, 8:14], self.qpos[:, 14:15]], axis = -1)
        v_r7 = np.clip(np.concatenate([self.qvel[:, 8:14], self.qvel[:, 14:15]], axis = -1), -8., 8.) * 0.2
        n_vel = np.clip(self.qvel[:, 16:22], -8., 8.) * 0.2

        # Expose Cartesian PD tracking error (eliminates hidden integrator wind-up on contact!)
        p_l_ctrl, _ = dvrk_fk_batch(RCM_LEFT, self.ctrl[:, 0:6])
        p_r_ctrl, _ = dvrk_fk_batch(RCM_RIGHT, self.ctrl[:, 8:14])
        l_err = (p_l_ctrl - geo['l_pinch']) * 20.
        r_err = (p_r_ctrl - geo['r_pinch']) * 20.

        R_l, R_r, R_n = geo['R_l'], geo['R_r'], geo['R_n']

        obs = np.concatenate([
            # Left arm (27)
            q_l7,
            v_l7,
            geo['l_pinch'] * 10.,
            R_l[:, :, 0],
            R_l[:, :, 1],
            l_err,
            self.ctrl[:, 6:7],
            # Right arm (27)
            q_r7,
            v_r7,
            geo['r_pinch'] * 10.,
            R_r[:, :, 0],
            R_r[:, :, 1],
            r_err,
            self.ctrl[:, 14:15],
            # Needle (36, smooth 6D orientation + velocity + both grasp targets + tip + arc mid)
            geo['n_pos'] * 10.,
            R_n[:, :, 0],
            R_n[:, :, 1],
            n_vel,
            geo['grasp_w'] * 10.,
            geo['grasp_tan'],
            geo['l_grasp_w'] * 10.,
            geo['l_grasp_tan'],
            geo['tip_w'] * 10.,
            geo['tip_dir'],
            geo['arc_mid_w'] * 10.,
            # Relative surgical geometry to per-world shifted holes & grasp points (20)
            (geo['grasp_w'] - geo['r_pinch']) * 20.,
            (geo['l_grasp_w'] - geo['l_throat']) * 20.,
            (geo['tip_w'] - self.hole_r_pos) * 20.,
            (geo['tip_w'] - self.hole_l_pos) * 20.,
            (geo['r_pinch'] - self.hole_r_pos) * 10.,
            (geo['l_pinch'] - self.hole_l_pos) * 10.,
            geo['hold_d'][:, None] * 20.,
            geo['l_hold_d'][:, None] * 20.,
            # Complete Markovian milestone flags (8)
            geo['r_held'][:, None].astype(np.float32),
            geo['l_held'][:, None].astype(np.float32),
            geo['over_hole_1'][:, None].astype(np.float32),
            geo['passed_hole_1'][:, None].astype(np.float32),
            geo['crossed_wound'][:, None].astype(np.float32),
            geo['under_hole_2'][:, None].astype(np.float32),
            geo['exited_hole_2'][:, None].astype(np.float32),
            geo['handed_off'][:, None].astype(np.float32),
        ], axis = -1).astype(np.float32)

        return np.nan_to_num(obs, nan = 0., posinf = 5., neginf = -5.)

    def reset_mask(self, mask: np.ndarray, draw_state):
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return

        for i in idxs:
            env_idx, state = draw_state()
            q, c, (ov1, p1, cw, u2, ex2, ho), woff = state[:4]
            self.qpos[i] = q
            self.qvel[i] = state[4] if len(state) > 4 else 0.
            self.ctrl[i] = c
            self.step_count[i] = 0
            self.env_indices[i] = int(env_idx)
            self.ep_success[i] = False

            self.over_hole_1[i] = ov1
            self.passed_hole_1[i] = p1
            self.crossed_wound[i] = cw
            self.under_hole_2[i] = u2
            self.exited_hole_2[i] = ex2
            self.handed_off[i] = ho

            self.ep_r_held[i] = False
            self.ep_hole1[i] = p1
            self.ep_wound[i] = cw
            self.ep_exit2[i] = ex2
            self.ep_handoff[i] = ho

            self.wound_off[i] = woff
            self.hole_r_pos[i] = HOLE_R_POS + woff
            self.hole_l_pos[i] = HOLE_L_POS + woff
            self.skin_center[i] = SKIN_CENTER + woff
            self.geom_pos_worlds[i] = self.base_geom_pos
            self.geom_pos_worlds[i, self.skin_gids] += woff[None]

        self.eng.set_world_tables(idxs, geom_pos = self.geom_pos_worlds[idxs])
        self.eng.reset_worlds(mask, qpos = self.qpos, qvel = self.qvel, ctrl = self.ctrl)

    def reset_all(self, draw_state) -> np.ndarray:
        self.reset_mask(np.ones(self.n_envs, dtype = bool), draw_state)
        return self.get_obs(self.geometry(self.qpos, update_progress = True))

    def step(self, actions: np.ndarray, draw_state) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, bool]]]:
        self.ctrl = apply_bimanual_delta(self.ctrl, actions)
        qp, qv = self.eng.step_np(ctrl = self.ctrl, substeps = self.substeps)

        bad = ~(np.all(np.isfinite(qp), axis = -1) & np.all(np.isfinite(qv), axis = -1))
        if np.any(bad):
            qp = np.where(bad[:, None], self.qpos, qp)
            qv = np.where(bad[:, None], 0., qv)

        self.qpos, self.qvel = qp, qv
        self.step_count += 1

        geo = self.geometry(self.qpos, update_progress = True)
        goal = geo['threaded'] & (~bad)
        rewards = goal.astype(np.float32)  # pure binary sparse reward (zero reward shaping!)
        self.ep_success |= goal
        dones = goal | (self.step_count >= self.max_steps) | bad

        completed: list[tuple[int, bool]] = []
        if np.any(dones):
            completed = [(int(self.env_indices[i]), bool(self.ep_success[i])) for i in np.flatnonzero(dones)]
            self.reset_mask(dones, draw_state)
            geo = self.geometry(self.qpos, update_progress = True)

        return self.get_obs(geo), rewards, dones, completed
