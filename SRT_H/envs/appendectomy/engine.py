from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from SRT_H.envs.common import CameraSpec, quat_normalize, render_nim_camera, render_nim_cameras, unpack_arm_state, unpack_jaw_state, unpack_physiology_state

# constants

TOOL_DISSECTOR = 0
TOOL_CAUTERY = 1
TOOL_ENDOLOOP = 2
TOOL_SCISSORS = 3
TOOL_SUCTION_IRRIGATOR = 4

TOOL_NAMES = {
    TOOL_DISSECTOR: 'Maryland Dissector',
    TOOL_CAUTERY: 'Bipolar Cautery',
    TOOL_ENDOLOOP: 'Endoloop Applicator',
    TOOL_SCISSORS: 'Metzenbaum Scissors',
    TOOL_SUCTION_IRRIGATOR: 'Suction-Irrigator',
}

FLUID_BLOOD = 0
FLUID_ENTERIC = 1
FLUID_SALINE = 2

COMPLICATION_KINDS = {
    'meso_bleed': 0,
    'artery_bleed': 1,
    'enteric_spill': 2,
    'lens_splatter': 3,
}

APPEND_VARIANT_CLASSIC = 0
APPEND_VARIANT_RETROCECAL = 1
APPEND_VARIANT_PELVIC = 2
APPEND_VARIANT_NAMES = {
    APPEND_VARIANT_CLASSIC: 'classic',
    APPEND_VARIANT_RETROCECAL: 'retrocecal',
    APPEND_VARIANT_PELVIC: 'pelvic',
}
APPEND_VARIANT_IDS = {name: idx for idx, name in APPEND_VARIANT_NAMES.items()}
VALID_APPEND_VARIANTS = ('classic', 'retrocecal', 'pelvic', 'random')

_CORE = None

def _get_core():
    global _CORE
    if _CORE is None:
        import nimporter_plus # noqa: F401
        from SRT_H.envs.nim import append_core
        _CORE = append_core
    return _CORE

# sim wrapper

@dataclass
class AppendConfig:
    dt: float = 1.0 / 60.0
    substeps: int = 12
    solver_iters: int = 2
    gravity: tuple[float, float, float] = (0.0, 0.0, -1.5)
    app_tear_force: float = 4.8

class AppendSim:
    def __init__(self, config: AppendConfig | None = None):
        self._core = _get_core()
        self._handle = self._core.create_sim()
        self.config = config or AppendConfig()
        self.apply_config(self.config)

    def __del__(self):
        handle = getattr(self, '_handle', None)
        if handle is not None:
            self._core.destroy_sim(handle)
            self._handle = None

    def apply_config(self, cfg: AppendConfig):
        self.config = cfg
        self._core.set_params(self._handle, cfg.dt, cfg.substeps, cfg.solver_iters, *cfg.gravity, cfg.app_tear_force)

    def init_anatomy(
        self,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        base_z_jitter: float = 0.0,
        artery_z_jitter: float = 0.0,
        app_scale: float = 1.0,
        bag_x_jitter: float = 0.0,
        bag_z_jitter: float = 0.0,
        anatomy_variant: str | int = 'classic',
    ):
        if isinstance(anatomy_variant, str):
            var_id = APPEND_VARIANT_IDS.get(anatomy_variant, APPEND_VARIANT_CLASSIC)
        else:
            var_id = int(anatomy_variant)
        self._core.init_anatomy(
            self._handle,
            float(offset[0]), float(offset[1]), float(offset[2]),
            float(base_z_jitter), float(artery_z_jitter), float(app_scale),
            float(bag_x_jitter), float(bag_z_jitter),
            int(var_id),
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
        self._core.step(self._handle, int(n_frames))

    def tissue_mesh(self) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        verts, v_org, tris, t_org = self._core.get_tissue_mesh(self._handle)
        return (
            np.asarray(verts, dtype = np.float64).reshape(-1, 3),
            np.asarray(v_org, dtype = np.int32),
            np.asarray(tris, dtype = np.int32).reshape(-1, 3),
            np.asarray(t_org, dtype = np.int32),
        )

    def vessel_state(self, vid: int) -> dict:
        pts, seg_cut, looped, coag, temp, radius = self._core.get_vessel(self._handle, int(vid))
        return {
            'pos': np.asarray(pts, dtype = np.float64).reshape(-1, 3),
            'seg_cut': np.asarray(seg_cut, dtype = bool),
            'looped': np.asarray(looped, dtype = bool),
            'coag': np.asarray(coag, dtype = np.float64),
            'temp': np.asarray(temp, dtype = np.float64),
            'radius': float(radius),
        }

    def loops(self) -> dict:
        pos, axis, tight, vid, nidx = self._core.get_loops(self._handle)
        return {
            'pos': np.asarray(pos, dtype = np.float64).reshape(-1, 3),
            'axis': np.asarray(axis, dtype = np.float64).reshape(-1, 3),
            'tightness': np.asarray(tight, dtype = np.float64),
            'vessel_id': np.asarray(vid, dtype = np.int32),
            'node_idx': np.asarray(nidx, dtype = np.int32),
        }

    def fibers(self) -> dict:
        ab, kind, intact = self._core.get_fibers(self._handle)
        return {
            'ab': np.asarray(ab, dtype = np.float64).reshape(-1, 2, 3),
            'kind': np.asarray(kind, dtype = np.int32),
            'intact': np.asarray(intact, dtype = bool),
        }

    def droplets(self) -> tuple[np.ndarray, np.ndarray]:
        pos, kind = self._core.get_droplets(self._handle)
        return np.asarray(pos, dtype = np.float64).reshape(-1, 3), np.asarray(kind, dtype = np.int32)

    def endobag_state(self) -> dict:
        f_arr, i_arr = self._core.get_endobag(self._handle)
        f = np.asarray(f_arr, dtype = np.float64)
        return {
            'mouth_pos': f[0:3].copy(),
            'axis': f[3:6].copy(),
            'tab_pos': f[6:9].copy(),
            'interior_pos': f[9:12].copy(),
            'open_radius': float(f[12]),
            'depth': float(f[13]),
            'closure': float(f[14]),
            'appendix_in_bag': bool(i_arr[0]),
            'closed': bool(i_arr[1]),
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
            'has_grasp': bool(flags[1]),
            'grasping_bag': bool(flags[2]),
            'cautery_active': bool(flags[3]),
        }
        out.update(self.arm_state(arm))
        return out

    def jaw_state(self, arm: int) -> dict:
        return unpack_jaw_state(*self._core.get_jaw_state(self._handle, int(arm)))

    def appendix_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        arr = np.asarray(self._core.get_appendix_pose(self._handle), dtype = np.float64)
        return arr[0:3].copy(), arr[3:6].copy(), arr[6:9].copy()

    def inject_complication(
        self,
        kind: str | int = 'meso_bleed',
        *,
        rate_ml_s: float = 2.6,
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
            'max_app_stress': float(out_f[3]), 'app_retraction_mm': float(out_f[4]), 'bag_extraction_mm': float(out_f[5]),
            'artery_prox_coag': float(out_f[6]), 'artery_dist_coag': float(out_f[7]), 'app_in_bag_frac': float(out_f[8]),
            'bag_closure': float(out_f[9]), 'peak_artery_temp_c': float(out_f[10]),
            'cecum_peak_stress': float(out_f[11]), 'grasp_slip_mm': float(out_f[12]), 'right_contact_force': float(out_f[13]),
            'smoke_level': float(out_f[14]), 'pool_vol_ml': float(out_f[15]),
            'blood_pool_ml': float(out_f[16]), 'enteric_pool_ml': float(out_f[17]), 'bile_pool_ml': float(out_f[17]),
            'saline_pool_ml': float(out_f[18]), 'pool_max_depth_mm': float(out_f[19]),
            'aspirated_blood_ml': float(out_f[20]), 'irrigated_saline_ml': float(out_f[21]),
            'lens_splatter': float(out_f[22]), 'active_bleed_rate_ml_s': float(out_f[23]),
            'window_fibers_intact': int(out_i[0]), 'window_fibers_total': int(out_i[1]),
            'leaf_fibers_intact': int(out_i[2]), 'leaf_fibers_total': int(out_i[3]),
            'base_loops': int(out_i[4]),
            'artery_prox_sealed': bool(out_i[5]), 'artery_dist_sealed': bool(out_i[6]),
            'artery_cut': bool(out_i[7]), 'base_cut': bool(out_i[8]),
            'artery_cleanly_divided': bool(out_i[9]), 'base_cleanly_divided': bool(out_i[10]),
            'cecum_injured': bool(out_i[11]), 'ileocolic_injured': bool(out_i[12]),
            'tissue_tears': int(out_i[13]), 'thermal_injuries': int(out_i[14]),
            'left_grasping': bool(out_i[15]), 'right_grasping_bag': bool(out_i[16]),
            'appendix_in_bag': bool(out_i[17]), 'bag_closed': bool(out_i[18]),
            'procedure_complete': bool(out_i[19]),
            'grasp_slip_events': int(out_i[20]), 'tool_collisions': int(out_i[21]),
            'dissect_spread_breaks': int(out_i[22]),
            'anatomy_variant': APPEND_VARIANT_NAMES.get(int(out_i[23]), 'classic'),
            'active_bleeders': int(out_i[24]), 'hemostasis_count': int(out_i[25]), 'lens_wash_count': int(out_i[26]),
        }

    def render_camera(self, cam: CameraSpec, *, include_depth: bool = False, include_seg: bool = False) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_camera(self._core, self._handle, cam, include_depth = include_depth, include_seg = include_seg)

    def render_cameras(self, cams: Sequence[CameraSpec], *, include_depth: bool = False, include_seg: bool = False) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_cameras(self._core, self._handle, cams, include_depth = include_depth, include_seg = include_seg)
