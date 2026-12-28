from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from SRT_H.envs.common import (
    CLOTH_MATERIALS,
    CameraSpec,
    NedoSurgicalCloth,
    quat_normalize,
    render_nim_camera,
    render_nim_cameras,
    resolve_cloth_backend,
    unpack_arm_state,
    unpack_jaw_state,
    unpack_physiology_state,
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# constants

TOOL_DISSECTOR = 0
TOOL_SCISSORS = 1
TOOL_NEEDLE_DRIVER = 2
TOOL_TACKER = 3
TOOL_SUCTION_IRRIGATOR = 4

TOOL_NAMES = {
    TOOL_DISSECTOR: 'Maryland Grasper',
    TOOL_SCISSORS: 'Cold Scissors',
    TOOL_NEEDLE_DRIVER: 'Needle Driver',
    TOOL_TACKER: 'Helical Tacker',
    TOOL_SUCTION_IRRIGATOR: 'Suction-Irrigator',
}

FLUID_BLOOD = 0
FLUID_ENTERIC = 1
FLUID_SALINE = 2

COMPLICATION_KINDS = {
    'adhesiolysis_bleed': 0,
    'epigastric_bleed': 1,
    'enteric_spill': 2,
    'lens_splatter': 3,
}

_CORE = None

def _get_core():
    global _CORE
    if not exists(_CORE):
        import nimporter_plus # noqa: F401
        from SRT_H.envs.nim import ventral_core
        _CORE = ventral_core
    return _CORE

# sim wrapper

@dataclass
class VentralConfig:
    dt: float = 1.0 / 60.0
    substeps: int = 12
    solver_iters: int = 2
    gravity: tuple[float, float, float] = (0.0, -0.75, -1.60)
    bowel_tear_force: float = 6.2
    cloth_backend: str = 'auto'
    nedo_device: str = 'cpu'

class VentralSim:
    def __init__(self, config: VentralConfig | None = None):
        self._core = _get_core()
        self._handle = self._core.create_sim()
        self.config = default(config, VentralConfig())
        self.cloth_backend = 'xpbd'
        self._nedo_mesh: NedoSurgicalCloth | None = None
        self.apply_config(self.config)

    def __del__(self):
        handle = getattr(self, '_handle', None)
        if exists(handle):
            self._core.destroy_sim(handle)
            self._handle = None

    def apply_config(self, cfg: VentralConfig):
        self.config = cfg
        self._core.set_params(self._handle, cfg.dt, cfg.substeps, cfg.solver_iters, *cfg.gravity, cfg.bowel_tear_force)
        backend = resolve_cloth_backend(cfg.cloth_backend)
        self.cloth_backend = backend
        use_nedo = backend == 'nedo'
        self._core.set_external_cloth(self._handle, use_nedo)
        if use_nedo:
            if self._nedo_mesh is None or self._nedo_mesh.device != cfg.nedo_device:
                self._nedo_mesh = NedoSurgicalCloth(
                    CLOTH_MATERIALS['composite_mesh'],
                    dt = cfg.dt,
                    gravity = cfg.gravity,
                    has_cooper = False,
                    device = cfg.nedo_device,
                )
        else:
            self._nedo_mesh = None

    def init_anatomy(
        self,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        defect_x_jitter: float = 0.0,
        defect_z_jitter: float = 0.0,
        defect_scale: float = 1.0,
    ):
        self._core.init_anatomy(
            self._handle,
            float(offset[0]), float(offset[1]), float(offset[2]),
            float(defect_x_jitter), float(defect_z_jitter), float(defect_scale),
        )
        if self._nedo_mesh is not None:
            rest_flat, init_flat, tris_flat, _inv_m, nx, ny = self._core.get_cloth_topology(self._handle)
            self._nedo_mesh.reset(
                np.asarray(rest_flat, dtype = np.float32).reshape(-1, 3),
                np.asarray(init_flat, dtype = np.float32).reshape(-1, 3),
                np.asarray(tris_flat, dtype = np.int32).reshape(-1, 3),
                nx = int(nx),
                ny = int(ny),
                dt = self.config.dt,
                gravity = self.config.gravity,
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

    def set_instrument_instant(self, arm: int, pos, quat, jaw: float, tool_mode: int = 0):
        p, q = np.asarray(pos, dtype = np.float64), quat_normalize(quat)
        self._core.set_instrument_instant(self._handle, int(arm), *map(float, p), *map(float, q), float(jaw), int(tool_mode))

    def set_instrument_target(self, arm: int, pos, quat, jaw: float, tool_mode: int = 0):
        p, q = np.asarray(pos, dtype = np.float64), quat_normalize(quat)
        self._core.set_instrument_target(self._handle, int(arm), *map(float, p), *map(float, q), float(jaw), int(tool_mode))

    def step(self, n_frames: int = 1):
        if self._nedo_mesh is None:
            self._core.step(self._handle, int(n_frames))
            return
        for _ in range(int(n_frames)):
            self._core.step(self._handle, 1)
            active, pv, pt, ps, cols, gmask = self._core.get_cloth_sync_state(self._handle)
            if active:
                pos_si, vel_si, f0, t0, f1, t1 = self._nedo_mesh.step(
                    pin_verts = pv,
                    pin_targets = pt,
                    pin_sources = ps,
                    colliders = cols,
                    grasp_mask = gmask,
                )
                self._core.set_cloth_external_state(
                    self._handle,
                    pos_si.reshape(-1).tolist(),
                    vel_si.reshape(-1).tolist(),
                    f0.tolist(), t0.tolist(), f1.tolist(), t1.tolist(),
                )
            self._core.finalize_external_cloth_frame(self._handle)

    def nedo_cloth_metrics(self) -> dict:
        if self._nedo_mesh is None:
            return {'cloth_backend': self.cloth_backend}
        return {
            'cloth_backend': self.cloth_backend,
            'mesh_min_wall_dist_mm': self._nedo_mesh.last_min_wall_dist_m * 1000.0,
            'mesh_arm_forces': tuple(f.copy() for f in self._nedo_mesh.last_arm_forces),
        }

    def tissue_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        verts, v_org, tris, t_org = self._core.get_tissue_mesh(self._handle)
        return (
            np.asarray(verts, dtype = np.float64).reshape(-1, 3),
            np.asarray(v_org, dtype = np.int32),
            np.asarray(tris, dtype = np.int32).reshape(-1, 3),
            np.asarray(t_org, dtype = np.int32),
        )

    def cloth_mesh(self) -> dict:
        verts, tris, nx, ny = self._core.get_cloth_mesh(self._handle)
        return {
            'pos': np.asarray(verts, dtype = np.float64).reshape(-1, 3),
            'tris': np.asarray(tris, dtype = np.int32).reshape(-1, 3),
            'nx': int(nx),
            'ny': int(ny),
        }

    def vessel_state(self, vid: int) -> dict:
        """vid: 0=LeftEpigastric, 1=RightEpigastric."""
        pts, radius, bleeding = self._core.get_vessel(self._handle, int(vid))
        return {
            'pos': np.asarray(pts, dtype = np.float64).reshape(-1, 3),
            'radius': float(radius),
            'bleeding': bool(bleeding),
        }

    def fibers(self) -> dict:
        ab, kind, intact = self._core.get_fibers(self._handle)
        return {
            'ab': np.asarray(ab, dtype = np.float64).reshape(-1, 2, 3),
            'kind': np.asarray(kind, dtype = np.int32),
            'intact': np.asarray(intact, dtype = bool),
        }

    def stitches(self) -> dict:
        ab, flags = self._core.get_stitches(self._handle)
        fl = np.asarray(flags, dtype = np.int32).reshape(-1, 3)
        return {
            'ab': np.asarray(ab, dtype = np.float64).reshape(-1, 2, 3),
            'left_bitten': fl[:, 0].astype(bool),
            'right_bitten': fl[:, 1].astype(bool),
            'placed': fl[:, 2].astype(bool),
        }

    def tacks(self) -> dict:
        pos, unsafe, lm = self._core.get_tacks(self._handle)
        return {
            'pos': np.asarray(pos, dtype = np.float64).reshape(-1, 3),
            'is_unsafe': np.asarray(unsafe, dtype = bool),
            'landmark': np.asarray(lm, dtype = np.int32),
        }

    def droplets(self) -> dict:
        pos, kind = self._core.get_droplets(self._handle)
        return {
            'pos': np.asarray(pos, dtype = np.float64).reshape(-1, 3),
            'is_enteric': np.asarray(kind, dtype = bool),
        }

    def landmarks(self) -> dict[str, np.ndarray]:
        arr = np.asarray(self._core.get_landmarks(self._handle), dtype = np.float64)
        return {
            'defect_center': arr[0:3].copy(),
            'bowel_com': arr[3:6].copy(),
            'mesh_medial': arr[6:9].copy(),
            'mesh_lateral': arr[9:12].copy(),
            'stitch_0': arr[12:15].copy(),
            'stitch_1': arr[15:18].copy(),
            'stitch_2': arr[18:21].copy(),
        }

    def instrument_state(self, arm: int) -> dict:
        st, flags = self._core.get_instrument(self._handle, int(arm))
        s = np.asarray(st, dtype = np.float64)
        out = {
            'pos': s[0:3].copy(), 'quat': s[3:7].copy(),
            'tip': s[7:10].copy(), 'back': s[10:13].copy(),
            'force': s[13:16].copy(), 'torque': s[16:19].copy(),
            'jaw': float(s[19]),
            'tool_mode': int(flags[0]),
            'grasp_target': int(flags[1]), # 0=none, 1=bowel/omentum, 2=composite mesh
            'tacker_firing': bool(flags[2]),
            'has_grasp': bool(flags[3]),
        }
        out.update(self.arm_state(arm))
        return out

    def jaw_state(self, arm: int) -> dict:
        return unpack_jaw_state(*self._core.get_jaw_state(self._handle, int(arm)))

    def inject_complication(
        self,
        kind: str | int = 'adhesiolysis_bleed',
        *,
        rate_ml_s: float = 2.4,
        initial_pool_ml: float = 4.2,
        splatter: float = 0.0,
        pos: Sequence[float] | None = None,
    ):
        kid = COMPLICATION_KINDS.get(kind, 0) if isinstance(kind, str) else int(kind)
        use_pos = pos is not None
        px, py, pz = (float(pos[0]), float(pos[1]), float(pos[2])) if use_pos else (0.0, 0.0, 0.0)
        self._core.inject_complication(
            self._handle, int(kid), float(rate_ml_s), float(initial_pool_ml), float(splatter),
            px, py, pz, bool(use_pos),
        )

    def add_fluid_pool(self, pos: Sequence[float], vol_ml: float, species: int = FLUID_BLOOD):
        self._core.add_fluid_pool(self._handle, float(pos[0]), float(pos[1]), float(pos[2]), float(vol_ml), int(species))

    def fluid_state(self) -> dict:
        f = np.asarray(self._core.get_fluid_state(self._handle), dtype = np.float64)
        return {
            'has_pool': bool(f[0] > 0.5),
            'pool_pos': f[1:4].copy(),
            'pool_depth_mm': float(f[4]),
            'has_bleeder': bool(f[5] > 0.5),
            'bleeder_pos': f[6:9].copy(),
            'bleeder_coag': float(f[9]),
            'bleeder_vessel_id': int(round(f[10])),
            'lens_splatter': float(f[11]),
        }

    def telemetry(self) -> dict:
        out_f, out_i = self._core.get_telemetry(self._handle)
        return {
            'time': float(out_f[0]), 'blood_loss_ml': float(out_f[1]), 'enteric_leak_ml': float(out_f[2]),
            'max_bowel_stress': float(out_f[3]), 'bowel_retraction_mm': float(out_f[4]),
            'defect_gap_mm': float(out_f[5]), 'defect_closure_frac': float(out_f[6]),
            'mesh_spread_frac': float(out_f[7]), 'defect_coverage_frac': float(out_f[8]),
            'right_contact_force': float(out_f[9]),
            'pool_vol_ml': float(out_f[10]), 'blood_pool_ml': float(out_f[11]),
            'enteric_pool_ml': float(out_f[12]), 'bile_pool_ml': float(out_f[12]),
            'saline_pool_ml': float(out_f[13]), 'pool_max_depth_mm': float(out_f[14]),
            'aspirated_blood_ml': float(out_f[15]), 'irrigated_saline_ml': float(out_f[16]),
            'lens_splatter': float(out_f[17]), 'active_bleed_rate_ml_s': float(out_f[18]),
            'adhesions_intact': int(out_i[0]), 'adhesions_total': int(out_i[1]),
            'bowel_reduced': bool(out_i[2]),
            'fascial_stitches': int(out_i[3]), 'fascia_closed': bool(out_i[4]),
            'mesh_positioned': bool(out_i[5]),
            'inner_tacks': int(out_i[6]), 'outer_tacks': int(out_i[7]),
            'safe_tacks': int(out_i[8]), 'unsafe_tacks': int(out_i[9]),
            'tack_inner_l': bool(out_i[10]), 'tack_inner_r': bool(out_i[11]),
            'tack_outer_sup_l': bool(out_i[12]), 'tack_outer_sup_r': bool(out_i[13]),
            'tack_outer_inf_l': bool(out_i[14]), 'tack_outer_inf_r': bool(out_i[15]),
            'bowel_injured': bool(out_i[16]), 'epigastric_injured': bool(out_i[17]),
            'tissue_tears': int(out_i[18]),
            'left_grasp_target': int(out_i[19]), 'right_grasp_target': int(out_i[20]),
            'procedure_complete': bool(out_i[21]),
            'tool_collisions': int(out_i[22]),
            'double_crown_complete': bool(out_i[23]),
            'active_bleeders': int(out_i[24]), 'hemostasis_count': int(out_i[25]), 'lens_wash_count': int(out_i[26]),
            'cloth_backend': self.cloth_backend,
        }

    def render_camera(self, cam: CameraSpec, *, include_depth: bool = False, include_seg: bool = False) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_camera(self._core, self._handle, cam, include_depth = include_depth, include_seg = include_seg)

    def render_cameras(self, cams: Sequence[CameraSpec], *, include_depth: bool = False, include_seg: bool = False) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_cameras(self._core, self._handle, cams, include_depth = include_depth, include_seg = include_seg)
