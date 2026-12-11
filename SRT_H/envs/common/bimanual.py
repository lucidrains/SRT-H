"""Shared 20-D relative bimanual action encoding/decoding for surgical environments."""

from __future__ import annotations

import numpy as np

from SRT_H.envs.common.math3d import (
    quat_conj,
    quat_mul,
    quat_normalize,
    quat_to_rot6d,
    rot6d_to_quat,
)


def encode_bimanual_action(
    curr_pos: list[np.ndarray],
    curr_quat: list[np.ndarray],
    left_target: tuple[np.ndarray, np.ndarray, float],
    right_target: tuple[np.ndarray, np.ndarray, float],
    pos_step_scale: float,
) -> np.ndarray:
    """Encode desired next-step world poses into a 20-D relative SRT action."""
    act = np.zeros(20, dtype = np.float32)
    for arm, (tp, tq, tj) in enumerate((left_target, right_target)):
        off = arm * 10
        dp = np.clip((np.asarray(tp) - curr_pos[arm]) / pos_step_scale, -1.0, 1.0)
        q_rel = quat_mul(quat_normalize(tq), quat_conj(curr_quat[arm]))
        if q_rel[3] < 0.0:
            q_rel = -q_rel
        act[off + 0:off + 3] = dp
        act[off + 3:off + 9] = quat_to_rot6d(q_rel)
        act[off + 9] = float(2.0 * np.clip(tj, 0.0, 1.0) - 1.0)
    return act


def decode_bimanual_action(
    action: np.ndarray,
    curr_pos: list[np.ndarray],
    curr_quat: list[np.ndarray],
    pos_step_scale: float,
    bounds_low: list[float],
    bounds_high: list[float],
) -> list[tuple[np.ndarray, np.ndarray, float]]:
    """Decode a 20-D relative SRT action into clamped next-step world (pos, quat, jaw) targets."""
    a = np.asarray(action, dtype = np.float64).reshape(20)
    targets = []
    for arm in (0, 1):
        off = arm * 10
        dp = np.clip(a[off:off + 3], -1.0, 1.0) * pos_step_scale
        q_delta = rot6d_to_quat(a[off + 3:off + 9])
        jaw = 0.5 * (float(np.clip(a[off + 9], -1.0, 1.0)) + 1.0)
        new_p = np.clip(curr_pos[arm] + dp, bounds_low, bounds_high)
        new_q = quat_normalize(quat_mul(q_delta, curr_quat[arm]))
        targets.append((new_p, new_q, jaw))
    return targets


def unpack_jaw_state(st, flags) -> dict:
    s = np.asarray(st, dtype = np.float64)
    return {
        'u_base': s[0:3].copy(),
        'u_tip': s[3:6].copy(),
        'l_base': s[6:9].copy(),
        'l_tip': s[9:12].copy(),
        'pinch_force': float(s[12]),
        'clamp_force': float(s[13]),
        'shear_force': float(s[14]),
        'slip_dist_mm': float(s[15]),
        'active_anchors': int(flags[0]),
        'slip_events': int(flags[1]),
        'grasped_organ_id': int(flags[2]),
    }
