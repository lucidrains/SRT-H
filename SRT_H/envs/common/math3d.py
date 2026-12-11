from __future__ import annotations

import numpy as np

# quaternion helpers (xyzw convention)

def quat_normalize(q: np.ndarray) -> np.ndarray:
    q = np.asarray(q, dtype = np.float64)
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0])

def quat_mul(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ax, ay, az, aw = a
    bx, by, bz, bw = b
    return np.array([
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by - ax * bz + ay * bw + az * bx,
        aw * bz + ax * by - ay * bx + az * bw,
        aw * bw - ax * bx - ay * by - az * bz
    ], dtype = np.float64)

def quat_conj(q: np.ndarray) -> np.ndarray:
    return np.array([-q[0], -q[1], -q[2], q[3]], dtype = np.float64)

def quat_from_axis_angle(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype = np.float64)
    n = np.linalg.norm(axis)
    if n < 1e-12 or abs(angle) < 1e-12:
        return np.array([0.0, 0.0, 0.0, 1.0])
    axis = axis / n
    s = np.sin(0.5 * angle)
    return np.array([axis[0] * s, axis[1] * s, axis[2] * s, np.cos(0.5 * angle)], dtype = np.float64)

def quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    x, y, z, w = quat_normalize(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z),     2 * (x * z + w * y)],
        [2 * (x * y + w * z),     1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y),     2 * (y * z + w * x),     1 - 2 * (x * x + y * y)]
    ], dtype = np.float64)

def rotmat_to_quat(R: np.ndarray) -> np.ndarray:
    tr = R[0, 0] + R[1, 1] + R[2, 2]
    if tr > 0:
        s = 2.0 * np.sqrt(tr + 1.0)
        return quat_normalize([(R[2, 1] - R[1, 2]) / s, (R[0, 2] - R[2, 0]) / s, (R[1, 0] - R[0, 1]) / s, 0.25 * s])
    if R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        return quat_normalize([0.25 * s, (R[0, 1] + R[1, 0]) / s, (R[0, 2] + R[2, 0]) / s, (R[2, 1] - R[1, 2]) / s])
    if R[1, 1] > R[2, 2]:
        s = 2.0 * np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        return quat_normalize([(R[0, 1] + R[1, 0]) / s, 0.25 * s, (R[1, 2] + R[2, 1]) / s, (R[0, 2] - R[2, 0]) / s])
    s = 2.0 * np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
    return quat_normalize([(R[0, 2] + R[2, 0]) / s, (R[1, 2] + R[2, 1]) / s, 0.25 * s, (R[1, 0] - R[0, 1]) / s])

def rot6d_to_quat(rot6d: np.ndarray) -> np.ndarray:
    a1 = np.asarray(rot6d[:3], dtype = np.float64)
    a2 = np.asarray(rot6d[3:6], dtype = np.float64)
    n1 = np.linalg.norm(a1)
    b1 = a1 / n1 if n1 > 1e-8 else np.array([1.0, 0.0, 0.0])
    a2 = a2 - np.dot(b1, a2) * b1
    n2 = np.linalg.norm(a2)
    b2 = a2 / n2 if n2 > 1e-8 else np.array([0.0, 1.0, 0.0])
    return rotmat_to_quat(np.column_stack([b1, b2, np.cross(b1, b2)]))

def quat_to_rot6d(q: np.ndarray) -> np.ndarray:
    R = quat_to_rotmat(q)
    return np.concatenate([R[:, 0], R[:, 1]]).astype(np.float32)

def quat_rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    return quat_to_rotmat(q) @ np.asarray(v, dtype = np.float64)

def quat_from_z_dir(z_dir: np.ndarray, up_hint: np.ndarray = np.array([0.0, 0.0, 1.0])) -> np.ndarray:
    z = np.asarray(z_dir, dtype = np.float64)
    z = z / max(float(np.linalg.norm(z)), 1e-9)
    x = np.cross(up_hint, z)
    if np.linalg.norm(x) < 1e-6:
        x = np.cross(np.array([1.0, 0.0, 0.0]), z)
    x = x / np.linalg.norm(x)
    y = np.cross(z, x)
    return rot6d_to_quat(np.concatenate([x, y]))

def quat_nlerp(q0: np.ndarray, q1: np.ndarray, alpha: float) -> np.ndarray:
    q1c = -q1 if float(np.dot(q0, q1)) < 0.0 else q1
    return quat_normalize(q0 * (1.0 - alpha) + q1c * alpha)

def quat_for_vessel_jaw(
    vessel_tangent: np.ndarray,
    fwd_hint: tuple[float, float, float] | np.ndarray = (0.0, 0.92718385, 0.37460659),
) -> np.ndarray:
    t = np.asarray(vessel_tangent, dtype = np.float64)
    tn = float(np.linalg.norm(t))
    e_hinge = t / tn if tn > 1e-9 else np.array([1.0, 0.0, 0.0])
    f = np.asarray(fwd_hint, dtype = np.float64)
    f = f - np.dot(f, e_hinge) * e_hinge
    fn = float(np.linalg.norm(f))
    if fn < 1e-6:
        alt = np.array([0.0, 1.0, 0.0]) if abs(e_hinge[1]) < 0.9 else np.array([0.0, 0.0, 1.0])
        f = alt - np.dot(alt, e_hinge) * e_hinge
        fn = float(np.linalg.norm(f))
    e_fwd = f / max(fn, 1e-9)
    return rotmat_to_quat(np.column_stack([e_hinge, np.cross(e_fwd, e_hinge), e_fwd]))

def vessel_jaw_quat(pts: np.ndarray, idx: int) -> np.ndarray:
    tang = pts[min(len(pts) - 1, idx + 1)] - pts[max(0, idx - 1)]
    return quat_for_vessel_jaw(-tang if tang[0] < 0.0 else tang)

def jaw_approach_target(
    inst_pos: np.ndarray,
    inst_quat: np.ndarray,
    tgt: np.ndarray,
    q_des: np.ndarray,
    bite_depth: float = 0.0080,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Back out along -e_fwd until laterally aligned, advance open into bite depth, then close."""
    e_fwd = quat_rotate(q_des, np.array([0.0, 0.0, 1.0]))
    e_open = quat_rotate(q_des, np.array([0.0, 1.0, 0.0]))
    e_hinge = np.cross(e_open, e_fwd)
    rel = tgt - inst_pos
    x_loc, y_loc, z_loc = float(np.dot(rel, e_hinge)), float(np.dot(rel, e_open)), float(np.dot(rel, e_fwd))
    r_bite_off = e_fwd * bite_depth

    if abs(x_loc) > 0.0032 or abs(y_loc) > 0.0024 or abs(float(np.dot(inst_quat, q_des))) < 0.96:
        return tgt - e_fwd * 0.011, 1.0, r_bite_off
    if abs(z_loc - bite_depth) > 0.0028:
        return tgt, 1.0, r_bite_off
    return tgt, 0.0, r_bite_off
