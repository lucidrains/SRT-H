"""Continuum surgical cloth physics powered by `mujoco_warp` (lucidrains fork) NeDO.

Wraps `mujoco_warp.mps.nedo.FlexNeDOEngine` (2D Stable Neo-Hookean triangle membrane,
dihedral hinge bending, cloth-cloth self-collision, analytic rigid-geom C^2 Coulomb
friction, penetration-free geometric truncation, and exact Newton's 3rd-law reaction
forces) for laparoscopic TAPP inguinal hernia (peritoneal flap + polypropylene mesh)
and IPOM-Plus ventral hernia (composite anti-adhesive barrier mesh).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Sequence

import numpy as np

VALID_CLOTH_BACKENDS = ('auto', 'nedo', 'xpbd')
VALID_NEDO_DEVICES = ('cpu', 'gpu')

# Dimensional coordinate scale (decimeters): maps 5-7 cm surgical patches to 0.5-0.7
# units, matching NeDO's pretrained spatial distribution and avoiding float32 area
# underflow while preserving exact SI dynamics & Newton's 3rd-law forces.
_SURGICAL_SCALE = 10.0

_NEDO_MOD: dict[str, Any] | None = None
_PRETRAINED_NETS: dict[str, Any] = {}


def _load_nedo_modules() -> dict[str, Any] | None:
    global _NEDO_MOD
    if _NEDO_MOD is not None:
        return _NEDO_MOD
    try:
        import mlx.core as mx
        from mujoco_warp.mps.nedo import (
            FlexNeDOEngine,
            GeomPrimitive,
            NeDOConfig,
            NeDONetwork,
            _GEOM_CAPSULE,
            _GEOM_PLANE,
        )
        _NEDO_MOD = {
            'mx': mx,
            'FlexNeDOEngine': FlexNeDOEngine,
            'GeomPrimitive': GeomPrimitive,
            'NeDOConfig': NeDOConfig,
            'NeDONetwork': NeDONetwork,
            'GEOM_CAPSULE': _GEOM_CAPSULE,
            'GEOM_PLANE': _GEOM_PLANE,
        }
    except Exception:
        _NEDO_MOD = None
    return _NEDO_MOD


def nedo_available() -> bool:
    """Return True when `mujoco_warp.mps.FlexNeDOEngine` and MLX are importable."""
    return _load_nedo_modules() is not None


def resolve_cloth_backend(backend: str = 'auto') -> str:
    """Resolve `'auto' | 'nedo' | 'xpbd'` into a concrete solver backend."""
    key = str(backend).strip().lower()
    if key not in VALID_CLOTH_BACKENDS:
        raise ValueError(f'invalid cloth_backend `{backend}`, expected one of {VALID_CLOTH_BACKENDS}')
    if key == 'xpbd':
        return 'xpbd'
    if nedo_available():
        return 'nedo'
    if key == 'nedo':
        raise ImportError(
            "cloth_backend='nedo' requires `mujoco_warp_lucidrains_fork[mlx]` "
            "(`mujoco_warp.mps.FlexNeDOEngine` + Apple Silicon `mlx`). "
            "Install it or pass `cloth_backend='xpbd'` for the Nim XPBD fallback."
        )
    return 'xpbd'


def _get_stream(mx, device: str):
    return mx.gpu if device == 'gpu' else mx.cpu


def _get_pretrained_network(device: str):
    if device not in _PRETRAINED_NETS:
        mods = _load_nedo_modules()
        assert mods is not None
        mx = mods['mx']
        with mx.stream(_get_stream(mx, device)):
            _PRETRAINED_NETS[device] = mods['NeDONetwork'].pretrained()
    return _PRETRAINED_NETS[device]


def _rot_from_z(z_dir: np.ndarray) -> np.ndarray:
    z = np.asarray(z_dir, dtype = np.float64)
    n = float(np.linalg.norm(z))
    if n < 1e-12:
        return np.eye(3, dtype = np.float32)
    z = z / n
    up = np.array([1.0, 0.0, 0.0]) if abs(z[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    x = np.cross(up, z)
    x /= max(float(np.linalg.norm(x)), 1e-12)
    y = np.cross(z, x)
    return np.column_stack([x, y, z]).astype(np.float32)


@dataclass(frozen = True)
class SurgicalClothMaterial:
    name: str
    tri_ke: float
    tri_ka: float
    edge_ke: float
    density_si: float
    gravity_scale: tuple[float, float, float]
    damping_rate: float
    wall_friction: float
    floor_friction: float
    jaw_friction: float
    contact_radius: float
    truncation_margin: float
    self_collision: bool
    self_collision_radius: float
    self_collision_stiffness: float
    iterations: int
    substeps: int = 1
    max_velocity: float = 1.4
    max_step_scale: float = 0.03


CLOTH_MATERIALS: dict[str, SurgicalClothMaterial] = {
    'peritoneum': SurgicalClothMaterial(
        name = 'peritoneum',
        tri_ke = 20.0,
        tri_ka = 32.0,
        edge_ke = 4.6e-4,
        density_si = 1.4,
        gravity_scale = (1.0, 0.72, 0.52),
        damping_rate = 6.5,
        wall_friction = 0.35,
        floor_friction = 0.42,
        jaw_friction = 0.12,
        contact_radius = 0.0012,
        truncation_margin = 0.0004,
        self_collision = True,
        self_collision_radius = 0.0020,
        self_collision_stiffness = 60.0,
        iterations = 4,
    ),
    'polypropylene_mesh': SurgicalClothMaterial(
        name = 'polypropylene_mesh',
        tri_ke = 34.0,
        tri_ka = 48.0,
        edge_ke = 9.5e-4,
        density_si = 1.5,
        gravity_scale = (1.0, 0.03, 0.08),
        damping_rate = 12.0,
        wall_friction = 1.05,
        floor_friction = 0.45,
        jaw_friction = 0.10,
        contact_radius = 0.0012,
        truncation_margin = 0.0004,
        self_collision = True,
        self_collision_radius = 0.0022,
        self_collision_stiffness = 80.0,
        iterations = 5,
    ),
    'composite_mesh': SurgicalClothMaterial(
        name = 'composite_mesh',
        tri_ke = 36.0,
        tri_ka = 52.0,
        edge_ke = 1.25e-3,
        density_si = 1.2,
        gravity_scale = (1.0, 0.03, 0.07),
        damping_rate = 12.0,
        wall_friction = 1.10,
        floor_friction = 0.45,
        jaw_friction = 0.10,
        contact_radius = 0.0012,
        truncation_margin = 0.0004,
        self_collision = True,
        self_collision_radius = 0.0024,
        self_collision_stiffness = 80.0,
        iterations = 5,
    ),
}


class NedoSurgicalCloth:
    """Single surgical cloth sheet driven by `FlexNeDOEngine` with cached Metal/MLX kernels."""

    def __init__(
        self,
        material: SurgicalClothMaterial,
        *,
        dt: float = 1.0 / 60.0,
        gravity: tuple[float, float, float] = (0.0, -0.65, -1.55),
        has_cooper: bool = False,
        device: str = 'cpu',
    ):
        assert device in VALID_NEDO_DEVICES, f'invalid nedo device `{device}`'
        mods = _load_nedo_modules()
        if mods is None:
            raise ImportError('mujoco_warp.mps.FlexNeDOEngine + mlx are required for NedoSurgicalCloth')
        self._mods = mods
        self._mx = mods['mx']
        self.device = device
        self._stream = _get_stream(self._mx, device)
        self.material = material
        self.dt = float(dt)
        self.gravity = tuple(float(x) for x in gravity)
        self.has_cooper = bool(has_cooper)

        self._engine: Any = None
        self._cache_key: tuple | None = None
        self._nvert: int = 0
        self._nx: int = 0
        self._ny: int = 0
        self._rest_si: np.ndarray | None = None
        self._geom_idx: dict[str, int] = {}
        self._jaw_radius_default = 0.00085
        self._jaw_half_len_default = 0.0062
        self._was_active: bool = False
        # Active rigid jaw-frame grasp strips: arm -> list of (vert_idx, local_offset_in_jaw_frame)
        self._arm_grasp_strip: list[list[tuple[int, np.ndarray]] | None] = [None, None]

        # Last-step diagnostic telemetry (SI units)
        self.last_min_wall_dist_m: float = 0.0
        self.last_arm_forces: tuple[np.ndarray, np.ndarray] = (np.zeros(3), np.zeros(3))
        self.last_arm_torques: tuple[np.ndarray, np.ndarray] = (np.zeros(3), np.zeros(3))

    def _build_geoms(self) -> list[Any]:
        S = _SURGICAL_SCALE
        GP = self._mods['GeomPrimitive']
        PLANE = self._mods['GEOM_PLANE']
        CAPSULE = self._mods['GEOM_CAPSULE']
        mat = self.material

        geoms = []
        self._geom_idx = {}

        def add_plane(name: str, pos_si: Sequence[float], normal: Sequence[float], friction: float):
            p = np.asarray(pos_si, dtype = np.float32) * S
            m = _rot_from_z(np.asarray(normal, dtype = np.float64))
            gid = len(geoms)
            self._geom_idx[name] = gid
            geoms.append(
                GP(
                    geom_id = gid,
                    geom_type = PLANE,
                    size = np.ones(3, dtype = np.float32),
                    pos = p,
                    mat = m,
                    prev_pos = p.copy(),
                    prev_mat = m.copy(),
                    friction = friction,
                    contact_stiffness = 800.0,
                )
            )

        def add_capsule(name: str, radius_si: float, half_len_si: float, pos_si: Sequence[float], friction: float, stiffness: float):
            p = np.asarray(pos_si, dtype = np.float32) * S
            m = np.eye(3, dtype = np.float32)
            gid = len(geoms)
            self._geom_idx[name] = gid
            geoms.append(
                GP(
                    geom_id = gid,
                    geom_type = CAPSULE,
                    size = np.array([radius_si * S, half_len_si * S, 0.0], dtype = np.float32),
                    pos = p,
                    mat = m,
                    prev_pos = p.copy(),
                    prev_mat = m.copy(),
                    friction = friction,
                    contact_stiffness = stiffness,
                )
            )

        add_plane('wall', (0.0, 0.0156, 0.030), (0.0, -1.0, 0.0), mat.wall_friction)
        add_plane('floor', (0.0, 0.0, 0.0040), (0.0, 0.0, 1.0), mat.floor_friction)
        add_plane('back', (0.0, -0.030, 0.030), (0.0, 1.0, 0.0), mat.floor_friction)

        if self.has_cooper:
            add_capsule('cooper', 0.0022, 0.0125, (-0.0195, 0.0138, 0.0154), mat.wall_friction, 750.0)

        for a in (0, 1):
            for blade in ('u', 'l'):
                add_capsule(
                    f'jaw_{a}_{blade}',
                    self._jaw_radius_default,
                    self._jaw_half_len_default,
                    (0.0, -0.05, 0.03),
                    mat.jaw_friction,
                    650.0,
                )
        return geoms

    def reset(
        self,
        rest_pos: np.ndarray,
        init_pos: np.ndarray,
        tris: np.ndarray,
        *,
        nx: int = 0,
        ny: int = 0,
        dt: float | None = None,
        gravity: tuple[float, float, float] | None = None,
    ) -> None:
        """Initialize or fast-reset the NeDO cloth engine (reusing compiled kernels when rest shape matches)."""
        if dt is not None:
            self.dt = float(dt)
        if gravity is not None:
            self.gravity = tuple(float(x) for x in gravity)

        S = _SURGICAL_SCALE
        rest_si = np.asarray(rest_pos, dtype = np.float32).reshape(-1, 3)
        init_si = np.asarray(init_pos, dtype = np.float32).reshape(-1, 3)
        faces = np.asarray(tris, dtype = np.int32).reshape(-1, 3)
        self._nvert = len(rest_si)
        self._nx = int(nx)
        self._ny = int(ny)
        self._rest_si = rest_si.astype(np.float64)
        self._was_active = False
        self._arm_grasp_strip = [None, None]

        # Translation-invariant shape key so anatomy offset jitter reuses compiled MLX kernels cleanly
        span = np.round((rest_si.max(axis = 0) - rest_si.min(axis = 0)) * 1e4).astype(int)
        key = (self._nvert, len(faces), tuple(span.tolist()), round(self.dt, 6), self.gravity, self.has_cooper)

        with self._mx.stream(self._stream):
            if self._engine is None or self._cache_key != key:
                mat = self.material
                gs = mat.gravity_scale
                g_scaled = (
                    self.gravity[0] * gs[0] * S,
                    self.gravity[1] * gs[1] * S,
                    self.gravity[2] * gs[2] * S,
                )
                cfg = self._mods['NeDOConfig'](
                    iterations = mat.iterations,
                    dt = self.dt / mat.substeps,
                    gravity = g_scaled,
                    damping_rate = mat.damping_rate,
                    tri_ke = mat.tri_ke,
                    tri_ka = mat.tri_ka,
                    edge_ke = mat.edge_ke * S,
                    density = mat.density_si / (S * S),
                    contact_radius = mat.contact_radius * S,
                    contact_stiffness = 800.0,
                    friction = mat.wall_friction,
                    friction_eps = 0.01 * S,
                    truncate = True,
                    truncation_margin = mat.truncation_margin * S,
                    max_log_scale = math.log(mat.max_step_scale),
                    step_min_scale = 1e-4,
                    self_collision = mat.self_collision,
                    self_collision_radius = mat.self_collision_radius * S,
                    self_collision_stiffness = mat.self_collision_stiffness,
                    max_velocity = mat.max_velocity * S,
                )
                geoms = self._build_geoms()
                net = _get_pretrained_network(self.device)
                self._engine = self._mods['FlexNeDOEngine'].from_cloth_mesh(
                    rest_si * S,
                    faces,
                    geoms = geoms,
                    config = cfg,
                    network = net,
                )
                self._cache_key = key

            self._engine.set_state(init_si * S, reset_history = True)
            self._engine.geom_scene.commit_poses()

        self.last_min_wall_dist_m = 0.0
        self.last_arm_forces = (np.zeros(3, dtype = np.float64), np.zeros(3, dtype = np.float64))
        self.last_arm_torques = (np.zeros(3, dtype = np.float64), np.zeros(3, dtype = np.float64))

    def _update_colliders(
        self,
        cols: np.ndarray,
        *,
        reset_prev: bool = False,
    ) -> tuple[np.ndarray, np.ndarray, list[np.ndarray], list[tuple[np.ndarray, np.ndarray]]]:
        S = _SURGICAL_SCALE
        scene = self._engine.geom_scene

        wall_y = float(cols[0])
        floor_z = float(cols[1])
        back_y = float(cols[2])

        scene.set_geom_pose(self._geom_idx['wall'], np.array([0.0, wall_y * S, 0.030 * S], np.float32), _rot_from_z([0.0, -1.0, 0.0]))
        scene.set_geom_pose(self._geom_idx['floor'], np.array([0.0, 0.0, floor_z * S], np.float32), _rot_from_z([0.0, 0.0, 1.0]))
        scene.set_geom_pose(self._geom_idx['back'], np.array([0.0, back_y * S, 0.030 * S], np.float32), _rot_from_z([0.0, 1.0, 0.0]))

        off = 3
        if self.has_cooper:
            ca = cols[off : off + 3]
            cb = cols[off + 3 : off + 6]
            mid_c = 0.5 * (ca + cb)
            scene.set_geom_pose(self._geom_idx['cooper'], (mid_c * S).astype(np.float32), _rot_from_z(cb - ca))
            off += 7

        jaw_mids: list[np.ndarray] = []
        jaw_frames: list[tuple[np.ndarray, np.ndarray]] = []
        for a in (0, 1):
            u_base = cols[off : off + 3]
            u_tip = cols[off + 3 : off + 6]
            l_base = cols[off + 7 : off + 10]
            l_tip = cols[off + 10 : off + 13]
            u_mid = 0.5 * (u_base + u_tip)
            l_mid = 0.5 * (l_base + l_tip)
            jaw_mids.extend([u_mid, l_mid])
            scene.set_geom_pose(self._geom_idx[f'jaw_{a}_u'], (u_mid * S).astype(np.float32), _rot_from_z(u_tip - u_base))
            scene.set_geom_pose(self._geom_idx[f'jaw_{a}_l'], (l_mid * S).astype(np.float32), _rot_from_z(l_tip - l_base))

            # Recover orthonormal jaw frame R = [eHinge, eOpen, eFwd] & mid-bite center
            fwd = (u_tip - u_base) + (l_tip - l_base)
            fn = float(np.linalg.norm(fwd))
            e_fwd = fwd / fn if fn > 1e-9 else np.array([0.0, 1.0, 0.0])
            open_v = (u_tip - l_tip) - float(np.dot(u_tip - l_tip, e_fwd)) * e_fwd
            on = float(np.linalg.norm(open_v))
            if on > 1e-8:
                e_open = open_v / on
            else:
                ref = np.array([0.0, 0.0, 1.0]) if abs(e_fwd[2]) < 0.9 else np.array([1.0, 0.0, 0.0])
                e_open = np.cross(ref, e_fwd)
                e_open /= max(float(np.linalg.norm(e_open)), 1e-9)
            e_hinge = np.cross(e_open, e_fwd)
            e_hinge /= max(float(np.linalg.norm(e_hinge)), 1e-9)
            e_open = np.cross(e_fwd, e_hinge)
            r_jaw = np.column_stack([e_hinge, e_open, e_fwd])
            p_jaw = 0.5 * (u_mid + l_mid)
            jaw_frames.append((p_jaw, r_jaw))
            off += 14

        clevis_0 = cols[off : off + 3].copy()
        clevis_1 = cols[off + 3 : off + 6].copy()

        if reset_prev:
            scene.commit_poses()
        return clevis_0, clevis_1, jaw_mids, jaw_frames

    def _edge_strip_neighbors(self, vi: int) -> list[int]:
        """Return immediate same-edge neighbors of `vi` (vertical along mesh border, horizontal along flap border)."""
        nx, ny = self._nx, self._ny
        if nx <= 0 or ny <= 0:
            return []
        stride = nx + 1
        iu, iv = vi % stride, vi // stride
        nbrs: list[int] = []
        if self.material.name == 'peritoneum':
            # Horizontal edge strip along peritoneal flap superior border
            for du in (-1, 1):
                u2 = iu + du
                if 0 <= u2 <= nx:
                    nbrs.append(iv * stride + u2)
        else:
            # Vertical edge strip along surgical mesh medial/lateral border (free to hinge open along iu!)
            for dv in (-1, 1):
                v2 = iv + dv
                if 0 <= v2 <= ny:
                    nbrs.append(v2 * stride + iu)
        return nbrs

    def step(
        self,
        *,
        pin_verts: Sequence[int],
        pin_targets: Sequence[float],
        pin_sources: Sequence[int],
        colliders: Sequence[float],
        grasp_mask: Sequence[int],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Advance NeDO cloth by one frame and return `(pos_si, vel_si, f0, t0, f1, t1)`."""
        assert self._engine is not None, 'call reset() before step()'
        S = _SURGICAL_SCALE
        cols = np.asarray(colliders, dtype = np.float64)
        first_active = not self._was_active
        self._was_active = True

        clevis_0, clevis_1, jaw_mids, jaw_frames = self._update_colliders(cols, reset_prev = first_active)
        wall_y = float(cols[0])
        floor_z = float(cols[1])

        pos_prev_s, _ = self._engine.get_state()
        pos_prev_si = (pos_prev_s[0] / S).astype(np.float64)

        # Resolve dynamic pins with priority: fixed base (0) > surgical tack (2) > arm grasp (3, 4) > peel fiber (1)
        priority = {0: 4, 2: 3, 3: 2, 4: 2, 1: 1}
        nvert = self._nvert
        pin_mask = np.zeros(nvert, dtype = bool)
        pin_tgt_si = np.zeros((nvert, 3), dtype = np.float32)
        best_prio = np.zeros(nvert, dtype = np.int32)
        arm_pin_verts: tuple[list[int], list[int]] = ([], [])

        pv = np.asarray(pin_verts, dtype = np.int32)
        pt = np.asarray(pin_targets, dtype = np.float32).reshape(-1, 3) if len(pin_targets) else np.zeros((0, 3), dtype = np.float32)
        ps = np.asarray(pin_sources, dtype = np.int32)

        has_peel_fibers = bool(np.any(ps == 1))
        arm_primary: list[tuple[int, np.ndarray] | None] = [None, None]

        for idx in range(len(pv)):
            vi = int(pv[idx])
            src = int(ps[idx])
            if src == 3:
                if arm_primary[0] is None:
                    arm_primary[0] = (vi, pt[idx].astype(np.float64))
                continue
            if src == 4:
                if arm_primary[1] is None:
                    arm_primary[1] = (vi, pt[idx].astype(np.float64))
                continue
            pr = priority.get(src, 1)
            if pr >= best_prio[vi]:
                best_prio[vi] = pr
                pin_mask[vi] = True
                pin_tgt_si[vi] = pt[idx]

        # Build / update rigid rest-spacing jaw-frame clamp strips (1 vertex while peel fibers intact;
        # 3-vertex border strip preserving exact rest edge spacing during mesh unfurling & flap closure)
        for a in (0, 1):
            if not grasp_mask[a] or arm_primary[a] is None:
                self._arm_grasp_strip[a] = None
                continue
            v0, p0_tgt = arm_primary[a]
            p_jaw, r_jaw = jaw_frames[a]
            if has_peel_fibers:
                # While peritoneal peel fibers are intact, pull only primary vertex within Nim's tether limit
                self._arm_grasp_strip[a] = None
                if priority[3 + a] >= best_prio[v0]:
                    best_prio[v0] = priority[3 + a]
                    pin_mask[v0] = True
                    pin_tgt_si[v0] = p0_tgt.astype(np.float32)
                    arm_pin_verts[a].append(v0)
                continue

            if self._arm_grasp_strip[a] is None or self._arm_grasp_strip[a][0][0] != v0:
                strip: list[tuple[int, np.ndarray]] = [(v0, r_jaw.T @ (p0_tgt - p_jaw))]
                for vn in self._edge_strip_neighbors(v0):
                    if best_prio[vn] >= 3:
                        continue
                    # Flat forceps jaws align the clamped ~12 mm border strip at its exact rest spacing
                    # (never crushes or inverts triangles, and straightens transport twists cleanly).
                    if self._rest_si is not None:
                        rel_w = self._rest_si[vn] - self._rest_si[v0]
                    else:
                        rel_w = pos_prev_si[vn] - pos_prev_si[v0]
                    p_vn = p0_tgt + rel_w
                    strip.append((vn, r_jaw.T @ (p_vn - p_jaw)))
                self._arm_grasp_strip[a] = strip

            for vi, r_loc in self._arm_grasp_strip[a]:
                if priority[3 + a] >= best_prio[vi]:
                    p_w = p_jaw + r_jaw @ r_loc
                    p_w[1] = min(p_w[1], wall_y - 0.0005)
                    p_w[2] = max(p_w[2], floor_z + 0.0005)
                    best_prio[vi] = priority[3 + a]
                    pin_mask[vi] = True
                    pin_tgt_si[vi] = p_w.astype(np.float32)
                    arm_pin_verts[a].append(vi)

        # Check if any arm is grasping or near the cloth bounding box to decide whether reactions are needed
        need_react = bool(grasp_mask[0] or grasp_mask[1])
        if not need_react:
            lo = pos_prev_si.min(axis = 0) - 0.018
            hi = pos_prev_si.max(axis = 0) + 0.018
            for jm in jaw_mids:
                if np.all(jm >= lo) and np.all(jm <= hi):
                    need_react = True
                    break

        with self._mx.stream(self._stream):
            react = self._engine.step(
                self.material.substeps,
                pin_targets = pin_tgt_si * S,
                pinned_mask = pin_mask,
                evaluate = True,
                return_reactions = need_react,
            )
            pos_s, vel_s = self._engine.get_state()

        pos_si = (pos_s[0] / S).astype(np.float64)
        vel_si = (vel_s[0] / S).astype(np.float64)
        self.last_min_wall_dist_m = float(np.min(wall_y - pos_si[:, 1]))

        f_arms = [np.zeros(3, dtype = np.float64), np.zeros(3, dtype = np.float64)]
        t_arms = [np.zeros(3, dtype = np.float64), np.zeros(3, dtype = np.float64)]
        clevises = (clevis_0, clevis_1)

        if react is not None:
            pvf = react['pin_vertex_forces'][0].astype(np.float64) / S
            gnf = react['geom_net_forces'][0].astype(np.float64) / S
            gnt = react['geom_net_torques'][0].astype(np.float64) / (S * S)

            for a in (0, 1):
                for vi in arm_pin_verts[a]:
                    fv = pvf[vi]
                    if np.all(np.isfinite(fv)):
                        f_arms[a] += fv
                        t_arms[a] += np.cross(pos_si[vi] - clevises[a], fv)
                for bi, blade in enumerate(('u', 'l')):
                    gid = self._geom_idx[f'jaw_{a}_{blade}']
                    fg = gnf[gid]
                    tg = gnt[gid]
                    if np.all(np.isfinite(fg)) and np.all(np.isfinite(tg)):
                        f_arms[a] += fg
                        t_arms[a] += tg + np.cross(jaw_mids[a * 2 + bi] - clevises[a], fg)

            # Soft safety clamp against single-frame transient projection impulses
            for a in (0, 1):
                fn = float(np.linalg.norm(f_arms[a]))
                if fn > 8.0:
                    f_arms[a] *= 8.0 / fn
                tn = float(np.linalg.norm(t_arms[a]))
                if tn > 0.25:
                    t_arms[a] *= 0.25 / tn

        self.last_arm_forces = (f_arms[0], f_arms[1])
        self.last_arm_torques = (t_arms[0], t_arms[1])
        return pos_si, vel_si, f_arms[0], t_arms[0], f_arms[1], t_arms[1]
