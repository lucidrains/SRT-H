"""Python wrapper for the Nim XPBD suturing & knot-tying core (via nimporter_plus)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from SRT_H.envs.common import CameraSpec, quat_normalize, render_nim_camera, render_nim_cameras, unpack_arm_state, unpack_jaw_state, unpack_physiology_state

_CORE = None


def _get_core():
    global _CORE
    if _CORE is None:
        import nimporter_plus  # noqa: F401
        from SRT_H.envs.nim import suture_core
        _CORE = suture_core
    return _CORE


@dataclass
class SutureConfig:
    dt: float = 1.0 / 60.0
    substeps: int = 25
    solver_iters: int = 2
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    suture_radius: float = 0.00055
    suture_total_mass: float = 0.0004
    bend_stiffness: float = 1.2e-7
    twist_stiffness: float = 1.0e-7
    mu_s: float = 0.42
    mu_d: float = 0.34
    tissue_young_modulus: float = 18000.0
    tissue_poisson: float = 0.42
    puncture_force: float = 0.65
    tissue_tear_force: float = 3.5
    floor_z: float = -0.002


class SutureSim:
    def __init__(self, config: SutureConfig | None = None):
        self._core = _get_core()
        self._handle = self._core.create_world()
        self.config = config or SutureConfig()
        self.apply_config(self.config)

    def __del__(self):
        handle = getattr(self, '_handle', None)
        if handle is not None:
            self._core.destroy_world(handle)
            self._handle = None

    def clear(self):
        self._core.clear_world(self._handle)

    def apply_config(self, cfg: SutureConfig):
        self.config = cfg
        self._core.set_params(
            self._handle,
            cfg.dt, cfg.substeps, cfg.solver_iters,
            cfg.gravity[0], cfg.gravity[1], cfg.gravity[2],
            cfg.suture_radius, cfg.suture_total_mass,
            cfg.bend_stiffness, cfg.twist_stiffness,
            cfg.mu_s, cfg.mu_d,
            cfg.tissue_young_modulus, cfg.tissue_poisson,
            cfg.puncture_force, cfg.tissue_tear_force,
            cfg.floor_z,
        )

    def init_suture(self, points: np.ndarray):
        pts = np.ascontiguousarray(points, dtype = np.float64)
        assert pts.ndim == 2 and pts.shape[1] == 3
        self._core.init_suture(self._handle, pts.ravel())

    def set_suture_pinned(self, idx: int, pinned: bool = True):
        self._core.set_suture_pinned(self._handle, int(idx), bool(pinned))

    def set_suture_pos(self, idx: int, pos: np.ndarray):
        self._core.set_suture_pos(self._handle, int(idx), float(pos[0]), float(pos[1]), float(pos[2]))

    def set_suture_ext_force(self, idx: int, force: np.ndarray):
        self._core.set_suture_ext_force(self._handle, int(idx), float(force[0]), float(force[1]), float(force[2]))

    def set_cylinder(self, p0, p1, radius: float, mu_s: float = 0.35, mu_d: float = 0.30):
        self._core.set_cylinder(
            self._handle,
            float(p0[0]), float(p0[1]), float(p0[2]),
            float(p1[0]), float(p1[1]), float(p1[2]),
            float(radius), float(mu_s), float(mu_d),
        )

    def init_needle(
        self,
        pos: np.ndarray,
        quat: np.ndarray,
        radius: float = 0.009,
        angle: float = 0.75 * np.pi,
        mass: float = 0.0005,
        swage_to_suture: bool = True,
    ):
        q = quat_normalize(quat)
        self._core.init_needle(
            self._handle,
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(radius), float(angle), float(mass), bool(swage_to_suture),
        )

    def init_wound_tissue(
        self,
        lip_width_x: float = 0.024,
        length_y: float = 0.036,
        height_z: float = 0.010,
        cleft_half_gap: float = 0.0025,
        nx: int = 4,
        ny: int = 5,
        nz: int = 2,
    ):
        self._core.init_wound_tissue(
            self._handle,
            float(lip_width_x), float(length_y), float(height_z), float(cleft_half_gap),
            int(nx), int(ny), int(nz),
        )

    def set_arm_config(self, arm: int, *, rcm_enabled: bool, latency_steps: int, rng_seed: int, packed_cfg: Sequence[float]):
        self._core.set_arm_config(self._handle, int(arm), bool(rcm_enabled), int(latency_steps), int(rng_seed), [float(x) for x in packed_cfg])

    def arm_state(self, arm: int) -> dict:
        return unpack_arm_state(self._core.get_arm_state(self._handle, int(arm)))

    def set_optics_config(self, enabled: bool, rng_seed: int, packed_cfg: Sequence[float]):
        self._core.set_optics_config(self._handle, bool(enabled), int(rng_seed), [float(x) for x in packed_cfg])

    def set_appearance_config(self, mode_id: int, rng_seed: int, packed_cfg: Sequence[float]):
        self._core.set_appearance_config(self._handle, int(mode_id), int(rng_seed), [float(x) for x in packed_cfg])

    def set_physiology_config(self, enabled: bool, rng_seed: int, packed_cfg: Sequence[float]):
        self._core.set_physiology_config(self._handle, bool(enabled), int(rng_seed), [float(x) for x in packed_cfg])

    def physiology_state(self) -> dict:
        return unpack_physiology_state(self._core.get_physiology_state(self._handle))

    def set_driver(self, arm: int, pos: np.ndarray, quat: np.ndarray, jaw_open: float):
        q = quat_normalize(quat)
        self._core.set_driver(
            self._handle, int(arm),
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(jaw_open),
        )

    def set_driver_instant(self, arm: int, pos: np.ndarray, quat: np.ndarray, jaw_open: float):
        q = quat_normalize(quat)
        self._core.set_driver_instant(
            self._handle, int(arm),
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(jaw_open),
        )

    def attach_driver_needle(self, arm: int, s_frac: float = 0.65):
        self._core.attach_driver_needle(self._handle, int(arm), float(s_frac))

    def step(self, n_steps: int = 1):
        self._core.step(self._handle, int(n_steps))

    def suture_positions(self) -> np.ndarray:
        return np.asarray(self._core.get_suture_pos(self._handle), dtype = np.float64).reshape(-1, 3)

    def suture_velocities(self) -> np.ndarray:
        return np.asarray(self._core.get_suture_vel(self._handle), dtype = np.float64).reshape(-1, 3)

    def suture_quats(self) -> np.ndarray:
        return np.asarray(self._core.get_suture_quats(self._handle), dtype = np.float64).reshape(-1, 4)

    def needle_pose(self) -> tuple[np.ndarray, np.ndarray]:
        out = np.asarray(self._core.get_needle_pose(self._handle), dtype = np.float64)
        return out[:3].copy(), out[3:].copy()

    def needle_arc_points(self, n_samples: int = 24) -> np.ndarray:
        return np.asarray(self._core.get_needle_arc_points(self._handle, int(n_samples)), dtype = np.float64).reshape(-1, 3)

    def tissue_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        verts, tris, lips = self._core.get_tissue_mesh(self._handle)
        return (
            np.asarray(verts, dtype = np.float64).reshape(-1, 3),
            np.asarray(tris, dtype = np.int32).reshape(-1, 3),
            np.asarray(lips, dtype = np.int32),
        )

    def anchors(self) -> np.ndarray:
        return np.asarray(self._core.get_anchors(self._handle), dtype = np.float64).reshape(-1, 7)

    def driver_state(self, arm: int) -> dict:
        out = np.asarray(self._core.get_driver_state(self._handle, int(arm)), dtype = np.float64)
        res = {
            'pos': out[0:3].copy(),
            'quat': out[3:7].copy(),
            'tip': out[7:10].copy(),
            'force': out[10:13].copy(),
            'torque': out[13:16].copy(),
        }
        res.update(self.arm_state(arm))
        res['back'] = res['pos'] - res['shaft_dir'] * 0.08
        return res

    def jaw_state(self, arm: int) -> dict:
        return unpack_jaw_state(*self._core.get_jaw_state(self._handle, int(arm)))

    def telemetry(self) -> dict[str, float]:
        out = self._core.get_telemetry(self._handle)
        return {
            'time': float(out[0]),
            'tip_contact_force': float(out[1]),
            'max_tissue_stress': float(out[2]),
            'puncture_events': int(round(out[3])),
            'exit_events': int(round(out[4])),
            'tear_events': int(round(out[5])),
            'tunnel_warnings': int(round(out[6])),
            'left_grasp_type': int(round(out[7])),
            'right_grasp_type': int(round(out[8])),
            'pinch_force': float(out[9]),
            'tool_collisions': int(round(out[10])),
        }

    def wound_gap(self) -> float:
        verts, _, lips = self.tissue_mesh()
        if len(verts) == 0:
            return 0.0
        z_top = verts[:, 2].max() - 0.002
        mid_y = np.abs(verts[:, 1]) < 0.012
        left_edge = verts[(lips == 0) & mid_y & (verts[:, 2] >= z_top)]
        right_edge = verts[(lips == 1) & mid_y & (verts[:, 2] >= z_top)]
        if len(left_edge) == 0 or len(right_edge) == 0:
            return 0.0
        return float(right_edge[:, 0].min() - left_edge[:, 0].max())

    def render_camera(
        self,
        cam: CameraSpec,
        *,
        show_anchors: bool = True,
        show_grid: bool = True,
        include_depth: bool = False,
        include_seg: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_camera(
            self._core, self._handle, cam, bool(show_anchors), bool(show_grid),
            include_depth = include_depth, include_seg = include_seg,
        )

    def render_cameras(
        self,
        cams: Sequence[CameraSpec],
        *,
        show_anchors: bool = True,
        show_grid: bool = True,
        include_depth: bool = False,
        include_seg: bool = False,
    ) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_cameras(
            self._core, self._handle, cams, bool(show_anchors), bool(show_grid),
            include_depth = include_depth, include_seg = include_seg,
        )
