from __future__ import annotations

import math

from einops import einsum
import mujoco
import numpy as np
from mujoco_warp.mps.robot import BatchedEngine

from suture_warp.assets import (
    ARC_MID_LOCAL,
    BRIDGE_BOT_Z,
    CLEVIS_LEN,
    GRASP_LOCAL,
    GRASP_TAN_LOCAL,
    HOLE_COL_HALF,
    HOLE_L_POS,
    HOLE_R_POS,
    JAW_PINCH_Z,
    NEEDLE_CENTER,
    RCM_LEFT,
    RCM_RIGHT,
    SKIN_CENTER,
    SKIN_TOP,
    TIP_DIR_LOCAL,
    TIP_LOCAL,
    TUNNEL_FLOOR_Z,
    WIRE_R,
    build_suture_xml,
    default,
    exists,
    unit,
)

# rotation & 2-stage articulated dVRK kinematics (scalar & vectorized)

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
    z, o = np.zeros_like(a), np.ones_like(a)

    if axis == 'x':
        rows = ([o, z, z], [z, c, -s], [z, s, c])
    elif axis == 'y':
        rows = ([c, z, s], [z, o, z], [-s, z, c])
    else:
        rows = ([c, -s, z], [s, c, z], [z, z, o])

    return np.stack([np.stack(r, -1) for r in rows], -2)

def batch_exp_so3(w: np.ndarray) -> np.ndarray:
    """Vectorized Rodrigues exponential map: (n, 3) -> (n, 3, 3)."""
    th = np.linalg.norm(w, axis = -1, keepdims = True)
    safe = np.maximum(th, 1e-8)
    k = w / safe
    kx, ky, kz = k[:, 0], k[:, 1], k[:, 2]
    z = np.zeros_like(kx)

    K = np.stack([
        np.stack([z, -kz, ky], -1),
        np.stack([kz, z, -kx], -1),
        np.stack([-ky, kx, z], -1),
    ], -2)
    K2 = einsum(K, K, 'n i j, n j k -> n i k')

    eye = np.broadcast_to(np.eye(3, dtype = np.float32), K.shape)
    sin_t = np.where(th > 1e-6, np.sin(th), th)[..., None]
    one_m_cos = np.where(th > 1e-6, 1. - np.cos(th), 0.5 * th * th)[..., None]
    return (eye + sin_t * K + one_m_cos * K2).astype(np.float32)

R_BASE = rot_x(math.pi)
R_BASE_F32 = R_BASE.astype(np.float32)
R_L_HOLD = rot_z(0.28) @ rot_x(math.pi - 0.42)
NYAW_NOMINAL = math.radians(30.)

# exact deep circular threading arc through Hole 1 -> deep wound cleft (z~13.5mm) -> Hole 2
ARC_PIVOT = np.array([float(SKIN_CENTER[0]), 0., SKIN_TOP + 0.0052], dtype = np.float64)
NEEDLE_ORIGIN_LOCAL = np.array([-NEEDLE_CENTER[0], -NEEDLE_CENTER[1], 0.], dtype = np.float64)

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
        v_loc = einsum(R_BASE_F32.T, v_w, 'i j, n j -> n i')
        ins = np.linalg.norm(v_loc, axis = -1)
        u = v_loc / np.maximum(ins[:, None], 1e-8)

        pitch = np.arcsin(np.clip(-u[:, 1], -0.999, 0.999))
        yaw = np.arctan2(u[:, 0], u[:, 2])
        R_shaft = einsum(R_BASE_F32, batch_rot('y', yaw), batch_rot('x', pitch), 'i j, n j k, n k l -> n i l')

        R_rem = einsum(R_shaft, R_jaw_w, 'n j i, n j k -> n i k')
        wp = np.arcsin(np.clip(R_rem[:, 2, 1], -0.999, 0.999))
        roll = np.arctan2(-R_rem[:, 0, 1], R_rem[:, 1, 1])
        wy = np.arctan2(-R_rem[:, 2, 0], R_rem[:, 2, 2])
        R_clevis = einsum(R_shaft, batch_rot('z', roll), batch_rot('x', wp), 'n i j, n j k, n k l -> n i l')

    return np.stack([yaw, pitch, ins, roll, wp, wy], axis = -1).astype(np.float32)

def solve_dvrk_ik(rcm: np.ndarray, pinch_w: np.ndarray, R_jaw_w: np.ndarray) -> np.ndarray:
    return solve_dvrk_ik_batch(rcm, np.asarray(pinch_w, dtype = np.float32)[None], np.asarray(R_jaw_w, dtype = np.float32)[None])[0]

def dvrk_fk_batch(rcm: np.ndarray, q6: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized exact 2-stage dVRK FK: (n, 6) -> (pinch_w (n, 3), R_jaw_w (n, 3, 3))."""
    yaw, pitch, ins, roll, wp, wy = (q6[:, k] for k in range(6))

    R_shaft = einsum(R_BASE_F32, batch_rot('y', yaw), batch_rot('x', pitch), 'i j, n j k, n k l -> n i l')
    R_prox = einsum(R_shaft, batch_rot('z', roll), batch_rot('x', wp), 'n i j, n j k, n k l -> n i l')
    R_jaw = einsum(R_prox, batch_rot('y', wy), 'n i j, n j k -> n i k')

    p_prox = rcm.astype(np.float32)[None] + R_shaft[:, :, 2] * ins[:, None]
    p_pinch = p_prox + R_prox[:, :, 2] * CLEVIS_LEN + R_jaw[:, :, 2] * JAW_PINCH_Z
    return p_pinch.astype(np.float32), R_jaw.astype(np.float32)

def needle_pose_on_arc(phi_deg: float, pivot: np.ndarray = ARC_PIVOT) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Needle world pose (n_pos, R_n, grasp_w) along the circular Hole 1 -> wound -> Hole 2 arc."""
    R_n = rot_x(0.5 * math.pi) @ rot_z(math.radians(phi_deg))
    n_pos = pivot - R_n @ NEEDLE_ORIGIN_LOCAL
    grasp_w = n_pos + R_n @ GRASP_LOCAL.astype(np.float64)
    return n_pos, R_n, grasp_w

# bimanual Cartesian EndoWrist control (maps (dx, dy, dz, wx, wy, wz, djaw) -> exact 2-stage dVRK IK)

CTRL_LO = np.array([-1.30, -1.30, 0.07, -3.05, -1.38, -1.38, -0.09, -0.09] * 2, dtype = np.float32)
CTRL_HI = np.array([+1.30, +1.30, 0.28, +3.05, +1.38, +1.38, +0.54, +0.54] * 2, dtype = np.float32)

L_POS_LO, L_POS_HI = np.array([-0.065, -0.045, 0.008], np.float32), np.array([0.015, 0.045, 0.075], np.float32)
R_POS_LO, R_POS_HI = np.array([-0.040, -0.045, 0.001], np.float32), np.array([0.075, 0.045, 0.080], np.float32)

L_POS_SCALE, L_ROT_SCALE, L_JAW_SCALE = 0.0030, 0.05, 0.06
R_POS_SCALE, R_ROT_SCALE, R_JAW_SCALE = 0.0048, 0.11, 0.22

def apply_bimanual_delta(ctrl: np.ndarray, actions: np.ndarray) -> np.ndarray:
    """Apply Cartesian EndoWrist deltas (left 7 + right 7) via exact 2-stage dVRK IK (zero gimbal lock)."""
    a = np.clip(np.asarray(actions, dtype = np.float32), -1., 1.)

    p_l, R_l = dvrk_fk_batch(RCM_LEFT, ctrl[:, 0:6])
    p_l = np.clip(p_l + a[:, 0:3] * L_POS_SCALE, L_POS_LO[None], L_POS_HI[None])
    R_l = einsum(batch_exp_so3(a[:, 3:6] * L_ROT_SCALE), R_l, 'n i j, n j k -> n i k')
    q_l6 = solve_dvrk_ik_batch(RCM_LEFT, p_l, R_l)
    j_l = np.clip(ctrl[:, 6] + a[:, 6] * L_JAW_SCALE, -0.09, 0.54)

    p_r, R_r = dvrk_fk_batch(RCM_RIGHT, ctrl[:, 8:14])
    p_r = np.clip(p_r + a[:, 7:10] * R_POS_SCALE, R_POS_LO[None], R_POS_HI[None])
    R_r = einsum(batch_exp_so3(a[:, 10:13] * R_ROT_SCALE), R_r, 'n i j, n j k -> n i k')
    q_r6 = solve_dvrk_ik_batch(RCM_RIGHT, p_r, R_r)
    j_r = np.clip(ctrl[:, 14] + a[:, 13] * R_JAW_SCALE, -0.09, 0.54)

    out = np.concatenate([q_l6, j_l[:, None], j_l[:, None], q_r6, j_r[:, None], j_r[:, None]], axis = -1)
    return np.clip(out, CTRL_LO[None], CTRL_HI[None]).astype(np.float32)

# 5-stage SGS backtrack state sampler (Hole 2 exit -> Hole 1 -> native table pickup)

def sample_reset_state(rng: np.random.Generator, *, w: float = 1.) -> tuple[np.ndarray, np.ndarray, tuple[bool, bool, bool, bool]]:
    """Smooth backtrack from near Hole 2 exit (w = 0) through Hole 1 to native table pickup (w = 1)."""
    w = float(np.clip(w, 0., 1.))

    nx = 0.040 + float(rng.uniform(-0.005, 0.005))
    ny = 0.002 + float(rng.uniform(-0.007, 0.007))
    d_nyaw = float(rng.uniform(-0.12, 0.12))

    n_spawn = np.array([nx, ny, WIRE_R + 0.0002], dtype = np.float64)
    R_n0 = rot_z(NYAW_NOMINAL + d_nyaw)
    gx, gy = (float(v) for v in (n_spawn + R_n0 @ GRASP_LOCAL.astype(np.float64))[:2])

    R_grasp = rot_z(d_nyaw) @ rot_x(math.pi)
    R_n_in_jaw = R_grasp.T @ R_n0

    p_l = (1. - w) * np.array([-0.036, -0.003, 0.025]) + w * np.array([-0.040, -0.006, 0.032]) + rng.uniform(-0.0015, 0.0015, size = 3)
    q_l6 = solve_dvrk_ik(RCM_LEFT, p_l, R_L_HOLD)
    l_jaw = float(0.26 + rng.uniform(-0.04, 0.04))

    p_lift = np.array([gx, gy, 0.046])
    p_clamp = np.array([gx, gy, 0.0018])
    p_hover = np.array([gx, gy, 0.032])
    p_home = np.array([0.044, -0.014, 0.048])

    _, R_n_poise, p_poise = needle_pose_on_arc(phi_deg = 64.)
    R_r_poise = R_n_poise @ R_n_in_jaw.T

    over_1 = passed_1 = crossed = under_2 = False

    if w <= 0.38:
        # Stage 1: pure curved EndoWrist supination arc through Hole 1 -> wound cleft -> Hole 2
        u = w / 0.38
        phi_deg = -60. + u * (64. - (-60.)) + float(rng.uniform(-1.5, 1.5))
        jitter = np.array([rng.uniform(-0.0004, 0.0004), rng.uniform(-0.0004, 0.0004), rng.uniform(-0.0003, 0.0003)])
        n_pos, R_n, p_r = needle_pose_on_arc(phi_deg, pivot = ARC_PIVOT + jitter)
        R_r = R_n @ R_n_in_jaw.T
        q_r6 = solve_dvrk_ik(RCM_RIGHT, p_r, R_r)
        r_jaw_q, r_jaw_c = 0.015, float(-0.05 + rng.uniform(-0.02, 0.02))
        n_quat = mat_to_quat(R_n)

        over_1 = phi_deg <= 52.
        passed_1 = phi_deg <= 26.
        crossed = phi_deg <= -20.
        under_2 = phi_deg <= -44.
    elif w <= 0.62:
        # Stage 2: transport & orient held needle from lifted over table -> poised over Hole 1
        if w <= 0.52:
            u = (w - 0.38) / 0.14
            p_r = (1. - u) * p_poise + u * p_lift
            R_r = slerp_mat(R_r_poise, R_grasp, u)
        else:
            u = (w - 0.52) / 0.10
            p_r = (1. - u) * p_lift + u * p_clamp
            R_r = R_grasp

        q_r6 = solve_dvrk_ik(RCM_RIGHT, p_r, R_r)
        r_jaw_q, r_jaw_c = 0.015, float(-0.05 + rng.uniform(-0.02, 0.02))
        R_n = R_r @ R_n_in_jaw
        n_pos = p_r - R_n @ GRASP_LOCAL.astype(np.float64)
        n_pos[2] = max(float(n_pos[2]), WIRE_R + 0.0002)
        n_quat = mat_to_quat(R_n)
    else:
        # Stages 3-5: open jaws -> hover -> native home pose (needle resting flat on table)
        n_pos, n_quat, R_r = n_spawn, mat_to_quat(R_n0), R_grasp

        if w <= 0.76:
            u = (w - 0.62) / 0.14
            p_r = p_clamp + np.array([rng.uniform(-0.0008, 0.0008), rng.uniform(-0.0008, 0.0008), 0.]) * u
            r_jaw_q = 0.015 + u * 0.345
            r_jaw_c = -0.05 + u * 0.41
        elif w <= 0.88:
            u = (w - 0.76) / 0.12
            p_r = (1. - u) * p_clamp + u * p_hover + np.array([rng.uniform(-0.003, 0.003), rng.uniform(-0.003, 0.003), 0.]) * u
            r_jaw_q = r_jaw_c = 0.36
        else:
            u = (w - 0.88) / 0.12
            p_r = (1. - u) * p_hover + u * p_home + np.array([rng.uniform(-0.004, 0.004), rng.uniform(-0.004, 0.004), rng.uniform(-0.0025, 0.0025)]) * u
            r_jaw_q = r_jaw_c = 0.36

        q_r6 = solve_dvrk_ik(RCM_RIGHT, p_r, R_r)

    qpos = np.concatenate([q_l6, [l_jaw, l_jaw], q_r6, [max(-0.02, r_jaw_q)] * 2, n_pos.astype(np.float32), n_quat]).astype(np.float32)
    ctrl = np.clip(np.concatenate([q_l6, [l_jaw, l_jaw], q_r6, [r_jaw_c, r_jaw_c]]).astype(np.float32), CTRL_LO, CTRL_HI)
    return qpos, ctrl, (over_1, passed_1, crossed, under_2)

# world-batched Metal GPU two-hole suturing environment

class BimanualSutureEnv:
    OBS_DIM = 74
    ACT_DIM = 14

    def __init__(self, n_envs: int = 256, max_steps: int = 140, substeps: int = 5, hole_half: float = HOLE_COL_HALF):
        self.n_envs = int(n_envs)
        self.max_steps = int(max_steps)
        self.substeps = int(substeps)
        self.hole_half = float(hole_half)

        self.mjm = mujoco.MjModel.from_xml_string(build_suture_xml(visual = False, hole_half = self.hole_half))
        self.eng = BatchedEngine(self.mjm, nworld = self.n_envs)

        self.qpos = np.tile(np.asarray(self.mjm.qpos0, dtype = np.float32), (self.n_envs, 1))
        self.qvel = np.zeros((self.n_envs, self.mjm.nv), dtype = np.float32)
        self.ctrl = np.zeros((self.n_envs, self.mjm.nu), dtype = np.float32)

        self.step_count = np.zeros(self.n_envs, dtype = np.int32)
        self.env_indices = np.zeros(self.n_envs, dtype = np.int32)
        self.ep_success = np.zeros(self.n_envs, dtype = bool)

        # sequential two-hole threading progress (zero intermediate reward; pure binary sparse at exit!)
        self.over_hole_1 = np.zeros(self.n_envs, dtype = bool)
        self.passed_hole_1 = np.zeros(self.n_envs, dtype = bool)
        self.crossed_wound = np.zeros(self.n_envs, dtype = bool)
        self.under_hole_2 = np.zeros(self.n_envs, dtype = bool)

        self._verify_fk()

    def _verify_fk(self):
        mjd = mujoco.MjData(self.mjm)
        q_chk, _, _ = sample_reset_state(np.random.default_rng(0), w = 0.)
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
        l_pinch, _ = dvrk_fk_batch(RCM_LEFT, qpos[:, 0:6])
        r_pinch, R_r = dvrk_fk_batch(RCM_RIGHT, qpos[:, 8:14])

        n_pos, n_quat = qpos[:, 16:19], qpos[:, 19:23]
        n_norm = np.linalg.norm(n_quat, axis = -1, keepdims = True)
        n_quat = np.where(n_norm > 1e-6, n_quat / np.maximum(n_norm, 1e-6), np.array([1., 0., 0., 0.], np.float32))

        grasp_w = n_pos + quat_rot(n_quat, GRASP_LOCAL[None])
        grasp_tan = quat_rot(n_quat, GRASP_TAN_LOCAL[None])
        tip_w = n_pos + quat_rot(n_quat, TIP_LOCAL[None])
        tip_dir = quat_rot(n_quat, TIP_DIR_LOCAL[None])
        arc_mid_w = n_pos + quat_rot(n_quat, ARC_MID_LOCAL[None])
        hold_d = np.linalg.norm(r_pinch - grasp_w, axis = -1).astype(np.float32)

        r_jaw_q = (0.5 * (qpos[:, 14] + qpos[:, 15])).astype(np.float32)
        r_jaw_c = (0.5 * (self.ctrl[:, 14] + self.ctrl[:, 15])).astype(np.float32)
        held = (hold_d < 0.011) & (r_jaw_q < 0.14) & (r_jaw_c < 0.08) & (r_pinch[:, 2] > SKIN_TOP + 0.001)

        d_hole_1 = np.hypot(tip_w[:, 0] - HOLE_R_POS[0], tip_w[:, 1] - HOLE_R_POS[1]).astype(np.float32)
        d_hole_2 = np.hypot(tip_w[:, 0] - HOLE_L_POS[0], tip_w[:, 1] - HOLE_L_POS[1]).astype(np.float32)

        hw = self.hole_half

        if update_progress:
            # Milestone 1: approach Hole 1 from above, then thread tip deep into Hole 1 tunnel
            self.over_hole_1 |= held & (d_hole_1 < hw + 0.0022) & (tip_w[:, 2] >= SKIN_TOP - 0.0015)
            in_hole_1 = (d_hole_1 < hw + 0.0012) & (tip_w[:, 2] <= BRIDGE_BOT_Z + 0.0005) & (tip_w[:, 2] >= TUNNEL_FLOOR_Z - 0.001) & (tip_dir[:, 2] < 0.15)
            self.passed_hole_1 |= held & self.over_hole_1 & in_hole_1

            # Milestone 2: stay DEEP underneath both bridges across the wound cleft into the left lip
            in_wound = (
                (tip_w[:, 0] <= SKIN_CENTER[0] - 0.0015)
                & (tip_w[:, 0] >= HOLE_L_POS[0] - 0.0020)
                & (np.abs(tip_w[:, 1] - SKIN_CENTER[1]) < hw + 0.0012)
                & (tip_w[:, 2] <= BRIDGE_BOT_Z + 0.0004)
                & (tip_w[:, 2] >= TUNNEL_FLOOR_Z - 0.001)
            )
            self.crossed_wound |= held & self.passed_hole_1 & in_wound

            # Milestone 3: reach directly UNDERNEATH Hole 2 from below (forbids flying over the left lip!)
            in_hole_2_sub = (d_hole_2 < hw + 0.0012) & (tip_w[:, 2] <= SKIN_TOP - 0.0018) & (tip_w[:, 2] >= TUNNEL_FLOOR_Z - 0.001)
            self.under_hole_2 |= held & self.crossed_wound & in_hole_2_sub

            # Cancel subterranean progress if needle pulls back above skin before reaching Hole 2 from below
            pulled_out = (tip_w[:, 2] > SKIN_TOP + 0.0005) & (~self.under_hole_2)
            self.passed_hole_1 &= (~pulled_out) & held
            self.crossed_wound &= (~pulled_out) & held
            self.under_hole_2 &= held
            self.over_hole_1 &= held | (~self.passed_hole_1)

        # Final pure binary sparse goal: tip emerges cleanly upward out of Hole 2 FROM BELOW!
        threaded = (
            held
            & self.passed_hole_1
            & self.crossed_wound
            & self.under_hole_2
            & (d_hole_2 < hw + 0.0014)
            & (tip_w[:, 2] >= SKIN_TOP + 0.0018)
            & (tip_dir[:, 2] > 0.25)
        )

        return dict(
            l_pinch = l_pinch,
            r_pinch = r_pinch,
            R_r = R_r,
            n_pos = n_pos,
            n_quat = n_quat,
            grasp_w = grasp_w,
            grasp_tan = grasp_tan,
            tip_w = tip_w,
            tip_dir = tip_dir,
            arc_mid_w = arc_mid_w,
            hold_d = hold_d,
            d_hole_1 = d_hole_1,
            d_hole_2 = d_hole_2,
            held = held,
            over_hole_1 = self.over_hole_1.copy(),
            passed_hole_1 = self.passed_hole_1.copy(),
            crossed_wound = self.crossed_wound.copy(),
            under_hole_2 = self.under_hole_2.copy(),
            threaded = threaded,
        )

    def get_obs(self, geo: dict[str, np.ndarray] | None = None) -> np.ndarray:
        geo = default(geo, self.geometry(self.qpos, update_progress = False))

        q_l7 = np.concatenate([self.qpos[:, 0:6], self.qpos[:, 6:7]], axis = -1)
        q_r7 = np.concatenate([self.qpos[:, 8:14], self.qpos[:, 14:15]], axis = -1)
        v_r7 = np.clip(np.concatenate([self.qvel[:, 8:14], self.qvel[:, 14:15]], axis = -1), -8., 8.) * 0.2
        R_r = geo['R_r']

        obs = np.concatenate([
            q_l7,
            geo['l_pinch'] * 10.,
            self.ctrl[:, 6:7],
            q_r7,
            v_r7,
            geo['r_pinch'] * 10.,
            R_r[:, :, 0],
            R_r[:, :, 1],
            R_r[:, :, 2],
            self.ctrl[:, 14:15],
            geo['n_pos'] * 10.,
            geo['n_quat'],
            geo['grasp_w'] * 10.,
            geo['grasp_tan'],
            geo['tip_w'] * 10.,
            geo['tip_dir'],
            (geo['grasp_w'] - geo['r_pinch']) * 20.,
            (geo['tip_w'] - HOLE_R_POS[None]) * 20.,
            (geo['tip_w'] - HOLE_L_POS[None]) * 20.,
            (geo['r_pinch'] - HOLE_R_POS[None]) * 10.,
            geo['hold_d'][:, None] * 20.,
            geo['held'][:, None].astype(np.float32),
            geo['over_hole_1'][:, None].astype(np.float32),
            geo['passed_hole_1'][:, None].astype(np.float32),
            geo['crossed_wound'][:, None].astype(np.float32),
        ], axis = -1).astype(np.float32)

        return np.nan_to_num(obs, nan = 0., posinf = 5., neginf = -5.)

    def reset_mask(self, mask: np.ndarray, draw_state):
        idxs = np.flatnonzero(mask)
        if len(idxs) == 0:
            return

        for i in idxs:
            env_idx, (q, c, (ov1, p1, cw, u2)) = draw_state()
            self.qpos[i] = q
            self.qvel[i] = 0.
            self.ctrl[i] = c
            self.step_count[i] = 0
            self.env_indices[i] = int(env_idx)
            self.ep_success[i] = False
            self.over_hole_1[i] = ov1
            self.passed_hole_1[i] = p1
            self.crossed_wound[i] = cw
            self.under_hole_2[i] = u2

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
        threaded = geo['threaded'] & (~bad)
        rewards = threaded.astype(np.float32)  # pure binary sparse reward
        self.ep_success |= threaded
        dones = threaded | (self.step_count >= self.max_steps) | bad

        completed: list[tuple[int, bool]] = []
        if np.any(dones):
            completed = [(int(self.env_indices[i]), bool(self.ep_success[i])) for i in np.flatnonzero(dones)]
            self.reset_mask(dones, draw_state)
            geo = self.geometry(self.qpos, update_progress = True)

        return self.get_obs(geo), rewards, dones, completed
