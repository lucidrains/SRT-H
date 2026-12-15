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


def build_proprio_joint(
    d0: dict,
    d1: dict,
    jaw0: float,
    jaw1: float,
    tool_onehot: np.ndarray | None = None,
    *,
    use_measured: bool = False,
) -> np.ndarray:
    """Pure robot proprioception (no privileged anatomy positions or phase counters).

    When `use_measured=True`, reads encoder-side FK poses (`measured_pos`, `measured_quat`,
    `measured_jaw`) including cable deadband, potentiometer homing bias, drift, and noise.
    """
    if use_measured and 'measured_pos' in d0 and 'measured_pos' in d1:
        p0, q0, j0 = d0['measured_pos'], d0['measured_quat'], float(d0.get('measured_jaw', jaw0))
        p1, q1, j1 = d1['measured_pos'], d1['measured_quat'], float(d1.get('measured_jaw', jaw1))
    else:
        p0, q0, j0 = d0['pos'], d0['quat'], float(jaw0)
        p1, q1, j1 = d1['pos'], d1['quat'], float(jaw1)
    parts = [
        p0, quat_to_rot6d(q0), [j0],
        p1, quat_to_rot6d(q1), [j1],
    ]
    if tool_onehot is not None:
        parts.append(tool_onehot)
    return np.concatenate(parts).astype(np.float32)


def build_sensor_tactile(
    d0: dict,
    d1: dict,
    j0: dict,
    j1: dict,
    *,
    sensor_model = None,
) -> np.ndarray:
    """Physical 18-D bimanual wrist F/T + jaw pinch/clamp/shear sensor reading."""
    raw = np.concatenate([
        d0['force'], d0['torque'], [j0['pinch_force'], j0['clamp_force'], j0['shear_force']],
        d1['force'], d1['torque'], [j1['pinch_force'], j1['clamp_force'], j1['shear_force']],
    ]).astype(np.float32)
    return sensor_model.read(raw) if sensor_model is not None else raw
