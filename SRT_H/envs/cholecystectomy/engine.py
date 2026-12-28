"""Python wrapper for the Nim XPBD cholecystectomy core (via nimporter_plus)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np

from SRT_H.envs.common import CameraSpec, quat_normalize, render_nim_camera, render_nim_cameras, unpack_arm_state, unpack_jaw_state, unpack_physiology_state

TOOL_DISSECTOR = 0
TOOL_CLIP_APPLIER = 1
TOOL_SCISSORS = 2
TOOL_HOOK_CAUTERY = 3
TOOL_SUCTION_IRRIGATOR = 4
TOOL_NAMES = {
    TOOL_DISSECTOR: 'Maryland Dissector',
    TOOL_CLIP_APPLIER: 'Clip Applier',
    TOOL_SCISSORS: 'Metzenbaum Scissors',
    TOOL_HOOK_CAUTERY: 'Monopolar L-Hook',
    TOOL_SUCTION_IRRIGATOR: 'Suction-Irrigator',
}

FLUID_BLOOD = 0
FLUID_BILE = 1
FLUID_SALINE = 2
FLUID_SPECIES_IDS = {'blood': FLUID_BLOOD, 'bile': FLUID_BILE, 'saline': FLUID_SALINE}

COMPLICATION_LIVER_BED_BLEED = 0
COMPLICATION_ARTERIAL_BLEED = 1
COMPLICATION_BILE_SPILL = 2
COMPLICATION_LENS_SPLATTER = 3
COMPLICATION_IDS = {
    'liver_bed_bleed': COMPLICATION_LIVER_BED_BLEED,
    'arterial_bleed': COMPLICATION_ARTERIAL_BLEED,
    'bile_spill': COMPLICATION_BILE_SPILL,
    'lens_splatter': COMPLICATION_LENS_SPLATTER,
}

CHOLE_VARIANT_CLASSIC = 0
CHOLE_VARIANT_LOW_PARALLEL_DUCT = 1
CHOLE_VARIANT_CATERPILLAR_ARTERY = 2
CHOLE_VARIANT_NAMES = {
    CHOLE_VARIANT_CLASSIC: 'classic',
    CHOLE_VARIANT_LOW_PARALLEL_DUCT: 'low_parallel_duct',
    CHOLE_VARIANT_CATERPILLAR_ARTERY: 'caterpillar_artery',
}
CHOLE_VARIANT_IDS = {name: idx for idx, name in CHOLE_VARIANT_NAMES.items()}
VALID_CHOLE_VARIANTS = ('classic', 'low_parallel_duct', 'caterpillar_artery', 'random')

_CORE = None


def _get_core():
    global _CORE
    if _CORE is None:
        import nimporter_plus  # noqa: F401
        from SRT_H.envs.nim import chole_core
        _CORE = chole_core
    return _CORE


@dataclass
class CholeConfig:
    dt: float = 1.0 / 60.0
    substeps: int = 12
    solver_iters: int = 2
    gravity: tuple[float, float, float] = (0.0, 0.0, -2.5)
    gb_tear_force: float = 4.5


class CholeSim:
    def __init__(self, config: CholeConfig | None = None):
        self._core = _get_core()
        self._handle = self._core.create_sim()
        self.config = config or CholeConfig()
        self.apply_config(self.config)

    def __del__(self):
        handle = getattr(self, '_handle', None)
        if handle is not None:
            self._core.destroy_sim(handle)
            self._handle = None

    def apply_config(self, cfg: CholeConfig):
        self.config = cfg
        self._core.set_params(
            self._handle,
            cfg.dt, cfg.substeps, cfg.solver_iters,
            cfg.gravity[0], cfg.gravity[1], cfg.gravity[2],
            cfg.gb_tear_force,
        )

    def init_anatomy(
        self,
        offset: tuple[float, float, float] = (0.0, 0.0, 0.0),
        duct_z_jitter: float = 0.0,
        artery_z_jitter: float = 0.0,
        gb_scale: float = 1.0,
        anatomy_variant: str | int = 'classic',
    ):
        if isinstance(anatomy_variant, str):
            var_id = CHOLE_VARIANT_IDS.get(anatomy_variant, CHOLE_VARIANT_CLASSIC)
        else:
            var_id = int(anatomy_variant)
        self._core.init_anatomy(
            self._handle,
            float(offset[0]), float(offset[1]), float(offset[2]),
            float(duct_z_jitter), float(artery_z_jitter), float(gb_scale),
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
        p = np.asarray(pos, dtype = np.float64)
        q = quat_normalize(quat)
        self._core.set_instrument_instant(
            self._handle, int(arm),
            float(p[0]), float(p[1]), float(p[2]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(jaw), int(tool_mode),
        )

    def set_instrument_target(self, arm: int, pos, quat, jaw: float, tool_mode: int = 0):
        p = np.asarray(pos, dtype = np.float64)
        q = quat_normalize(quat)
        self._core.set_instrument_target(
            self._handle, int(arm),
            float(p[0]), float(p[1]), float(p[2]),
            float(q[0]), float(q[1]), float(q[2]), float(q[3]),
            float(jaw), int(tool_mode),
        )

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
        pts, seg_cut, clipped, radius = self._core.get_vessel(self._handle, int(vid))
        return {
            'pos': np.asarray(pts, dtype = np.float64).reshape(-1, 3),
            'seg_cut': np.asarray(seg_cut, dtype = bool),
            'clipped': np.asarray(clipped, dtype = bool),
            'radius': float(radius),
        }

    def clips(self) -> dict:
        pos, axis, vid, nidx = self._core.get_clips(self._handle)
        return {
            'pos': np.asarray(pos, dtype = np.float64).reshape(-1, 3),
            'axis': np.asarray(axis, dtype = np.float64).reshape(-1, 3),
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
        return (
            np.asarray(pos, dtype = np.float64).reshape(-1, 3),
            np.asarray(kind, dtype = np.int32),
        )

    def instrument_state(self, arm: int) -> dict:
        st, tool_mode, has_grasp = self._core.get_instrument(self._handle, int(arm))
        s = np.asarray(st, dtype = np.float64)
        out = {
            'pos': s[0:3].copy(),
            'quat': s[3:7].copy(),
            'tip': s[7:10].copy(),
            'back': s[10:13].copy(),
            'force': s[13:16].copy(),
            'torque': s[16:19].copy(),
            'jaw': float(s[19]),
            'tool_mode': int(tool_mode),
            'has_grasp': bool(has_grasp),
        }
        out.update(self.arm_state(arm))
        return out

    def jaw_state(self, arm: int) -> dict:
        return unpack_jaw_state(*self._core.get_jaw_state(self._handle, int(arm)))

    def gb_com_and_neck(self) -> tuple[np.ndarray, np.ndarray]:
        arr = np.asarray(self._core.get_gb_com(self._handle), dtype = np.float64)
        return arr[0:3].copy(), arr[3:6].copy()

    def inject_complication(
        self,
        kind: str | int = 'liver_bed_bleed',
        *,
        rate_ml_s: float = 2.6,
        initial_pool_ml: float = 0.0,
        splatter: float = 0.0,
        pos: Sequence[float] | None = None,
    ):
        kind_id = COMPLICATION_IDS[kind] if isinstance(kind, str) else int(kind)
        if pos is not None:
            p = np.asarray(pos, dtype = np.float64)
            tx, ty, tz, use_pos = float(p[0]), float(p[1]), float(p[2]), True
        else:
            tx, ty, tz, use_pos = 0.0, 0.0, 0.0, False
        self._core.inject_complication(
            self._handle, int(kind_id),
            float(rate_ml_s), float(initial_pool_ml), float(splatter),
            tx, ty, tz, bool(use_pos),
        )

    def add_fluid_pool(self, pos: Sequence[float], vol_ml: float, species: str | int = 'blood'):
        sp = FLUID_SPECIES_IDS[species] if isinstance(species, str) else int(species)
        p = np.asarray(pos, dtype = np.float64)
        self._core.add_fluid_pool(self._handle, float(p[0]), float(p[1]), float(p[2]), float(vol_ml), int(sp))

    def fluid_state(self) -> dict:
        arr = np.asarray(self._core.get_fluid_state(self._handle), dtype = np.float64)
        return {
            'has_pool': bool(arr[0] > 0.5),
            'pool_pos': arr[1:4].copy(),
            'pool_depth_mm': float(arr[4]),
            'has_bleeder': bool(arr[5] > 0.5),
            'bleeder_pos': arr[6:9].copy(),
            'bleeder_coag': float(arr[9]),
            'bleeder_vessel_id': int(round(arr[10])),
            'lens_splatter': float(arr[11]),
        }

    def telemetry(self) -> dict:
        out_f, out_i = self._core.get_telemetry(self._handle)
        return {
            'time': float(out_f[0]),
            'blood_loss_ml': float(out_f[1]),
            'bile_leak_ml': float(out_f[2]),
            'max_gb_stress': float(out_f[3]),
            'gb_retraction_mm': float(out_f[4]),
            'gb_extraction_mm': float(out_f[5]),
            'liver_peak_stress': float(out_f[6]),
            'grasp_slip_mm': float(out_f[7]),
            'right_contact_force': float(out_f[8]),
            'peak_tissue_temp': float(out_f[9]),
            'smoke_level': float(out_f[10]),
            'pool_vol_ml': float(out_f[11]),
            'blood_pool_ml': float(out_f[12]),
            'bile_pool_ml': float(out_f[13]),
            'saline_pool_ml': float(out_f[14]),
            'pool_max_depth_mm': float(out_f[15]),
            'aspirated_blood_ml': float(out_f[16]),
            'irrigated_saline_ml': float(out_f[17]),
            'lens_splatter': float(out_f[18]),
            'active_bleed_rate_ml_s': float(out_f[19]),
            'calot_fibers_intact': int(out_i[0]),
            'calot_fibers_total': int(out_i[1]),
            'bed_fibers_intact': int(out_i[2]),
            'bed_fibers_total': int(out_i[3]),
            'duct_clips': int(out_i[4]),
            'artery_clips': int(out_i[5]),
            'duct_cut': bool(out_i[6]),
            'artery_cut': bool(out_i[7]),
            'duct_cleanly_divided': bool(out_i[8]),
            'artery_cleanly_divided': bool(out_i[9]),
            'cbd_injured': bool(out_i[10]),
            'tissue_tears': int(out_i[11]),
            'left_grasping': bool(out_i[12]),
            'right_tool': int(out_i[13]),
            'critical_view_achieved': bool(out_i[14]),
            'procedure_complete': bool(out_i[15]),
            'grasp_slip_events': int(out_i[16]),
            'tool_collisions': int(out_i[17]),
            'dissect_spread_breaks': int(out_i[18]),
            'anatomy_variant': CHOLE_VARIANT_NAMES.get(int(out_i[19]), 'classic'),
            'broken_tets': int(out_i[20]),
            'thermal_ablated_tets': int(out_i[21]),
            'thermal_injuries': int(out_i[22]),
            'active_bleeders': int(out_i[23]),
            'hemostasis_count': int(out_i[24]),
            'lens_wash_count': int(out_i[25]),
        }

    def render_camera(self, cam: CameraSpec, *, include_depth: bool = False, include_seg: bool = False) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_camera(self._core, self._handle, cam, include_depth = include_depth, include_seg = include_seg)

    def render_cameras(self, cams: Sequence[CameraSpec], *, include_depth: bool = False, include_seg: bool = False) -> np.ndarray | dict[str, np.ndarray]:
        return render_nim_cameras(self._core, self._handle, cams, include_depth = include_depth, include_seg = include_seg)
