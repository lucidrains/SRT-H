"""Laparoscopic Ventral / Incisional Hernia Repair (IPOM-Plus) Gymnasium environment for SRT-H."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from SRT_H.envs.common import (
    AppearanceConfig,
    DvrkArmConfig,
    EcmConfig,
    EcmRig,
    OpticsConfig,
    PhysiologyConfig,
    SRT_CAMERA_NAMES,
    TactileSensorModel,
    VALID_ACTION_FRAMES,
    VALID_OBS_MODES,
    build_arm_telemetry,
    build_obs_space,
    build_proprio_joint,
    build_sensor_tactile,
    configure_sim_appearance,
    configure_sim_arms,
    configure_sim_optics,
    configure_sim_physiology,
    decode_bimanual_action,
    encode_bimanual_action,
    quat_from_z_dir,
    quat_normalize,
    quat_rotate,
    quat_to_rot6d,
    render_obs_views,
    resolve_appearance_config,
    resolve_arm_config,
    resolve_ecm_config,
    resolve_optics_config,
    resolve_physiology_config,
    sync_commanded_poses,
)
from SRT_H.envs.ventral_hernia.engine import (
    TOOL_DISSECTOR,
    TOOL_NEEDLE_DRIVER,
    TOOL_SCISSORS,
    TOOL_SUCTION_IRRIGATOR,
    TOOL_TACKER,
    VentralConfig,
    VentralSim,
)
from SRT_H.envs.ventral_hernia.render import (
    default_ventral_cameras,
    render_ventral_camera,
    render_ventral_quad,
    srt_ventral_cameras,
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# constants

VENTRAL_PHASES: list[str] = [
    'grasp adherent bowel loop for gentle countertraction',
    'lyse bowel and omental adhesions from abdominal wall',
    'reduce freed bowel safely away from hernia defect',
    'place inferior midline fascial closure suture',
    'place central midline fascial closure suture',
    'place superior midline fascial closure suture',
    'grasp composite barrier mesh and center over closed defect',
    'bimanually unfurl and flatten composite mesh across wall',
    'fire inner crown tacks medially around closed fascia',
    'fire superior outer crown tacks lateral to epigastric vessels',
    'fire inferior outer crown left tack lateral to epigastric',
    'fire inferior outer crown right tack to complete double crown',
]

VENTRAL_CORRECTIVE_COMMANDS: list[str] = [
    'aspirate pooled fluid and irrigate abdominal cavity',
    'apply direct tip tamponade to active adhesiolysis bleeder',
    'wash blood splatter from laparoscope lens',
    'stay close to the abdominal wall during adhesiolysis to avoid enterotomy',
    'keep inner and outer crown tacks clear of bilateral epigastric vessels',
    'ensure bowel is reduced safely inferiorly before suturing or tacking',
]

CORRECTIVE_TO_RIGHT_TOOL: dict[int, int] = {
    0: TOOL_SUCTION_IRRIGATOR,
    1: TOOL_SUCTION_IRRIGATOR,
    2: TOOL_SUCTION_IRRIGATOR,
    3: TOOL_SCISSORS,
    4: TOOL_TACKER,
    5: TOOL_DISSECTOR,
}

COMPLICATION_PRESETS: dict[str, dict[str, Any] | None] = {
    'none': None,
    'adhesiolysis_bleed': dict(kind = 'adhesiolysis_bleed', trigger_step = 46, rate_ml_s = 2.4, initial_pool_ml = 4.2, splatter = 0.0),
    'splatter_bleed': dict(kind = 'adhesiolysis_bleed', trigger_step = 46, rate_ml_s = 2.4, initial_pool_ml = 4.6, splatter = 0.65),
    'enteric_spill': dict(kind = 'enteric_spill', trigger_step = 46, rate_ml_s = 0.0, initial_pool_ml = 4.0, splatter = 0.0),
}

PHASE_TO_RIGHT_TOOL: dict[int, int] = {
    0: TOOL_DISSECTOR,
    1: TOOL_SCISSORS,
    2: TOOL_DISSECTOR,
    3: TOOL_NEEDLE_DRIVER,
    4: TOOL_NEEDLE_DRIVER,
    5: TOOL_NEEDLE_DRIVER,
    6: TOOL_DISSECTOR,
    7: TOOL_DISSECTOR,
    8: TOOL_TACKER,
    9: TOOL_TACKER,
    10: TOOL_TACKER,
    11: TOOL_TACKER,
}

# Anatomical IPOM-Plus abdominal trocar RCM port locations (m) and nominal insertion axes
DEFAULT_PORTS: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((-0.056, -0.110, 0.007), (0.32, 0.92, 0.22)),
    ((0.051, -0.114, 0.015), (-0.28, 0.94, 0.18)),
)

# env

class VentralHerniaEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(
        self,
        config: VentralConfig | None = None,
        max_steps: int = 460,
        render_size: tuple[int, int] = (320, 240),
        pos_step_scale: float = 0.0044,
        randomize_scale: float = 0.0020,
        obs_mode: str = 'state',
        obs_image_size: tuple[int, int] = (84, 84),
        camera_names: tuple[str, ...] = SRT_CAMERA_NAMES,
        include_depth: bool = False,
        include_seg: bool = False,
        arm_config: str | DvrkArmConfig = 'nominal',
        optics_config: str | OpticsConfig | None = None,
        appearance_config: str | AppearanceConfig | None = None,
        physiology_config: str | PhysiologyConfig | None = None,
        ecm_config: str | EcmConfig | None = None,
        action_frame: str = 'world',
        complication_config: str | dict[str, Any] | None = None,
        cloth_backend: str | None = None,
    ):
        super().__init__()
        assert obs_mode in VALID_OBS_MODES, f'invalid obs_mode `{obs_mode}`, expected one of {VALID_OBS_MODES}'
        assert action_frame in VALID_ACTION_FRAMES, f'invalid action_frame `{action_frame}`, expected one of {VALID_ACTION_FRAMES}'
        cfg = default(config, VentralConfig())
        if exists(cloth_backend):
            cfg = VentralConfig(
                dt = cfg.dt, substeps = cfg.substeps, solver_iters = cfg.solver_iters,
                gravity = cfg.gravity, bowel_tear_force = cfg.bowel_tear_force,
                cloth_backend = cloth_backend, nedo_device = cfg.nedo_device,
            )
        self.sim = VentralSim(cfg)
        self.arm_config = resolve_arm_config(arm_config)
        self.optics_config = resolve_optics_config(optics_config, self.arm_config)
        self.appearance_config = resolve_appearance_config(appearance_config)
        self.physiology_config = resolve_physiology_config(physiology_config)
        self.ecm_config = resolve_ecm_config(ecm_config)
        self.action_frame = action_frame
        self._ecm_rig = EcmRig(
            (0.000, -0.110, 0.034), (0.000, 0.015, 0.032),
            baseline_m = 0.010, fov_deg = 48.0, cfg = self.ecm_config,
        )
        self._tactile_sensor = TactileSensorModel(self.arm_config)
        self._wrist_cam_jitters: list[dict[str, np.ndarray]] | None = None
        self.max_steps = max_steps
        self.render_size = render_size
        self.pos_step_scale = pos_step_scale
        self.randomize_scale = randomize_scale
        self.obs_mode = obs_mode
        self.obs_image_size = (int(obs_image_size[0]), int(obs_image_size[1]))
        self.camera_names = tuple(camera_names)
        self.include_depth = bool(include_depth)
        self.include_seg = bool(include_seg)
        self.rng = np.random.default_rng(0)

        self.proprio_base_dim = 20
        self.num_right_tools = 5
        self.privileged_state_slice = slice(27, None)
        self.joint_dim = self.proprio_base_dim + self.num_right_tools if obs_mode == 'pixels' else 81
        self.tactile_dim = 18
        self.action_space = spaces.Box(-1.0, 1.0, shape = (20,), dtype = np.float32)
        self.observation_space = build_obs_space(
            self.joint_dim, self.tactile_dim,
            obs_mode = obs_mode, obs_image_size = self.obs_image_size,
            num_views = len(self.camera_names), include_depth = self.include_depth, include_seg = self.include_seg,
        )

        if isinstance(complication_config, str):
            key = complication_config.strip().lower()
            if key not in COMPLICATION_PRESETS:
                raise ValueError(f'unknown complication_config `{complication_config}`, expected one of {tuple(COMPLICATION_PRESETS)}')
            self.complication_config = dict(COMPLICATION_PRESETS[key]) if COMPLICATION_PRESETS[key] is not None else None
        elif isinstance(complication_config, dict):
            self.complication_config = dict(complication_config)
        else:
            self.complication_config = None
        self._complication_triggered = False
        self._prev_hemostasis = 0
        self._prev_lens_wash = 0

        self._step_count = 0
        self._inst_pos = [np.zeros(3), np.zeros(3)]
        self._inst_quat = [np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])]
        self._inst_jaw = [1.0, 1.0]
        self._right_tool = TOOL_DISSECTOR
        self._anatomy_offset = np.zeros(3)

    def set_right_tool(self, tool_mode: int):
        self._right_tool = int(tool_mode)

    def _set_inst_immediate(self, arm: int, pos: np.ndarray, quat: np.ndarray, jaw: float, tool: int = 0):
        self._inst_pos[arm] = np.asarray(pos, dtype = np.float64).copy()
        self._inst_quat[arm] = quat_normalize(quat)
        self._inst_jaw[arm] = float(np.clip(jaw, 0.0, 1.0))
        if arm == 1:
            self._right_tool = int(tool)
        self.sim.set_instrument_instant(arm, self._inst_pos[arm], self._inst_quat[arm], self._inst_jaw[arm], tool)

    def _reset_scene(self):
        r = self.randomize_scale
        off = self.rng.uniform(-r, r, size = 3)
        off[1] *= 0.40
        self._anatomy_offset = off

        self.sim.init_anatomy(
            offset = tuple(float(x) for x in off),
            defect_x_jitter = float(self.rng.uniform(-0.40 * r, 0.40 * r)),
            defect_z_jitter = float(self.rng.uniform(-0.40 * r, 0.40 * r)),
            defect_scale = float(1.0 + self.rng.uniform(-0.04, 0.04) * float(r > 0)),
        )
        self._wrist_cam_jitters = configure_sim_arms(
            self.sim, DEFAULT_PORTS, self.arm_config, self.rng, anatomy_offset = off,
        )
        self._tactile_sensor.reset(self.rng)
        configure_sim_optics(self.sim, self.optics_config, self.rng)
        configure_sim_appearance(self.sim, self.appearance_config, self.rng)
        configure_sim_physiology(self.sim, self.physiology_config, self.rng)
        self._ecm_rig.reset(self.rng, anatomy_offset = off)

        q_left = quat_from_z_dir(np.array([0.32, 0.92, 0.22]))
        q_right = quat_from_z_dir(np.array([-0.28, 0.94, 0.18]))
        p_left = np.array([-0.026, -0.022, 0.028]) + off
        p_right = np.array([0.024, -0.024, 0.032]) + off

        self._set_inst_immediate(0, p_left, q_left, 1.0, 0)
        self._set_inst_immediate(1, p_right, q_right, 1.0, TOOL_DISSECTOR)
        self.sim.step(4)

    def camera_frame(self) -> tuple[np.ndarray, np.ndarray]:
        return self._ecm_rig.frame_tuple()

    def compute_relative_action(self, left_target, right_target) -> np.ndarray:
        return encode_bimanual_action(
            self._inst_pos, self._inst_quat, left_target, right_target, self.pos_step_scale,
            action_frame = self.action_frame,
            camera_rotmat = self._ecm_rig.frame_rotmat() if self.action_frame == 'camera' else None,
        )

    def _all_cameras(self, width: int, height: int, *, d0: dict | None = None, d1: dict | None = None):
        cams = default_ventral_cameras(self.sim, width = width, height = height, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig)
        cams.update(srt_ventral_cameras(self.sim, width = width, height = height, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig, d0 = d0, d1 = d1))
        return cams

    def _render_obs_views(self, *, d0: dict | None = None, d1: dict | None = None) -> dict[str, np.ndarray]:
        w, h = self.obs_image_size
        if all(c in ('endo_left', 'endo_right', 'wrist_left', 'wrist_right') for c in self.camera_names):
            cams = srt_ventral_cameras(
                self.sim, width = w, height = h,
                wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig, d0 = d0, d1 = d1,
            )
        else:
            cams = self._all_cameras(w, h, d0 = d0, d1 = d1)
        return render_obs_views(
            self.sim, cams, self.camera_names,
            include_depth = self.include_depth, include_seg = self.include_seg,
        )

    def _get_obs(self, d0: dict | None = None, d1: dict | None = None, tel: dict | None = None) -> dict[str, np.ndarray]:
        d0 = d0 if exists(d0) else self.sim.instrument_state(0)
        d1 = d1 if exists(d1) else self.sim.instrument_state(1)
        tool_oh = np.zeros(self.num_right_tools, dtype = np.float64)
        tool_oh[min(self.num_right_tools - 1, max(0, self._right_tool))] = 1.0

        if self.obs_mode == 'pixels':
            joint = build_proprio_joint(
                d0, d1, self._inst_jaw[0], self._inst_jaw[1], tool_oh,
                use_measured = self.arm_config.uses_measured_proprio,
                camera_frame = self._ecm_rig.frame_tuple() if self.action_frame == 'camera' else None,
            )
            tactile = build_sensor_tactile(
                d0, d1, self.sim.jaw_state(0), self.sim.jaw_state(1),
                sensor_model = self._tactile_sensor,
            )
            obs = {'joint_state': joint, 'tactile': tactile}
            obs.update(self._render_obs_views(d0 = d0, d1 = d1))
            return obs

        tel = tel if exists(tel) else self.sim.telemetry()
        lm = self.sim.landmarks()
        off = self._anatomy_offset

        bite_l = d0['pos'] + quat_rotate(d0['quat'], np.array([0.0, 0.0, 0.0085]))
        bite_r = d1['pos'] + quat_rotate(d1['quat'], np.array([0.0, 0.0, 0.0085]))
        barrel_r = d1['pos'] + quat_rotate(d1['quat'], np.array([0.0, 0.0, 0.0110]))
        needle_r = d1['pos'] + quat_rotate(d1['quat'], np.array([-0.0032, 0.0052, 0.0146]))

        fibs = self.sim.fibers()
        if np.any(fibs['intact']):
            ab = fibs['ab'][fibs['intact']]
            pts = 0.28 * ab[:, 0] + 0.72 * ab[:, 1]
            active_adh = pts[int(np.argmin(pts[:, 0]))]
        else:
            active_adh = lm['defect_center']

        sts = self.sim.stitches()
        active_bite = lm['defect_center']
        for i in range(len(sts['placed'])):
            if not sts['placed'][i]:
                active_bite = sts['ab'][i, 1] if not sts['right_bitten'][i] else sts['ab'][i, 0]
                break

        if not tel['tack_inner_l']:
            active_tack = np.array([-0.011, 0.0128, 0.032]) + off
        elif not tel['tack_inner_r']:
            active_tack = np.array([0.011, 0.0128, 0.032]) + off
        elif not tel['tack_outer_sup_l']:
            active_tack = np.array([-0.0285, 0.0128, 0.0445]) + off
        elif not tel['tack_outer_sup_r']:
            active_tack = np.array([0.0285, 0.0128, 0.0445]) + off
        elif not tel['tack_outer_inf_l']:
            active_tack = np.array([-0.0285, 0.0128, 0.0185]) + off
        else:
            active_tack = np.array([0.0285, 0.0128, 0.0185]) + off

        adh_frac = tel['adhesions_intact'] / max(1, tel['adhesions_total'])
        progress = np.array([
            adh_frac,
            np.clip(tel['bowel_retraction_mm'] / 15.0, 0.0, 2.0),
            float(tel['bowel_reduced']),
            tel['fascial_stitches'] / 3.0,
            tel['defect_closure_frac'],
            float(tel['fascia_closed']),
            tel['mesh_spread_frac'],
            tel['defect_coverage_frac'],
            float(tel['mesh_positioned']),
            float(tel['tack_inner_l']),
            float(tel['tack_inner_r']),
            float(tel['tack_outer_sup_l']),
            float(tel['tack_outer_sup_r']),
            float(tel['tack_outer_inf_l']),
            float(tel['tack_outer_inf_r']),
        ], dtype = np.float64)

        fl = self.sim.fluid_state()
        pool_rel = (fl['pool_pos'] - d1['tip']) if fl['has_pool'] else np.zeros(3, dtype = np.float64)
        bleeder_rel = (fl['bleeder_pos'] - d1['tip']) if fl['has_bleeder'] else np.zeros(3, dtype = np.float64)
        fluid_flags = np.array([
            np.clip((tel['blood_pool_ml'] + tel['enteric_pool_ml']) / 5.0, 0.0, 2.5),
            float(tel['active_bleeders'] > 0),
            tel['lens_splatter'],
        ], dtype = np.float64)

        joint = np.concatenate([
            d0['pos'], quat_to_rot6d(d0['quat']), [self._inst_jaw[0], float(tel['left_grasp_target']) / 2.0],
            d1['pos'], quat_to_rot6d(d1['quat']), [self._inst_jaw[1]], tool_oh, [float(tel['right_grasp_target']) / 2.0],
            lm['defect_center'] - bite_l,
            lm['bowel_com'] - bite_l,
            lm['mesh_medial'] - bite_l,
            lm['mesh_lateral'] - bite_r,
            active_adh - bite_r,
            active_bite - needle_r,
            active_tack - barrel_r,
            lm['stitch_0'] - needle_r,
            lm['stitch_1'] - needle_r,
            lm['stitch_2'] - needle_r,
            progress,
            pool_rel, bleeder_rel, fluid_flags,
        ]).astype(np.float32)

        any_inj = float(tel['bowel_injured'] or tel['epigastric_injured'])
        tactile = np.concatenate([
            d0['force'], d0['torque'], d1['force'], d1['torque'],
            [
                tel['max_bowel_stress'], tel['blood_loss_ml'], tel['enteric_leak_ml'], any_inj,
                tel['defect_closure_frac'], tel['defect_coverage_frac'],
            ],
        ]).astype(np.float32)

        obs = {'joint_state': joint, 'tactile': tactile}
        if self.obs_mode == 'state_pixels':
            obs.update(self._render_obs_views(d0 = d0, d1 = d1))
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed = seed)
        if exists(seed):
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._complication_triggered = False
        self._prev_hemostasis = 0
        self._prev_lens_wash = 0
        self._reset_scene()
        d0, d1 = self.sim.instrument_state(0), self.sim.instrument_state(1)
        tel = self.sim.telemetry()
        return self._get_obs(d0, d1, tel), {
            'is_success': False,
            'telemetry': tel,
            'arm_telemetry': build_arm_telemetry(d0, d1),
            'ecm_pose': self._ecm_rig.telemetry(),
            'physiology': self.sim.physiology_state(),
            'phase': VENTRAL_PHASES[0],
        }

    def step(self, action: np.ndarray, *, right_tool: int | None = None):
        if exists(right_tool):
            self._right_tool = int(right_tool)

        targets = decode_bimanual_action(
            action, self._inst_pos, self._inst_quat, self.pos_step_scale,
            [-0.08, -0.06, -0.01], [0.08, 0.05, 0.08],
            action_frame = self.action_frame,
            camera_rotmat = self._ecm_rig.frame_rotmat() if self.action_frame == 'camera' else None,
        )
        for arm, (new_p, new_q, jaw) in enumerate(targets):
            self._inst_pos[arm], self._inst_quat[arm], self._inst_jaw[arm] = new_p, new_q, jaw
            self.sim.set_instrument_target(arm, new_p, new_q, jaw, 0 if arm == 0 else self._right_tool)

        self.sim.step(1)
        self._step_count += 1
        if self.complication_config is not None and not self._complication_triggered:
            trig = int(self.complication_config.get('trigger_step', 46))
            if self._step_count >= trig:
                self._complication_triggered = True
                self.sim.inject_complication(
                    self.complication_config.get('kind', 'adhesiolysis_bleed'),
                    rate_ml_s = float(self.complication_config.get('rate_ml_s', 2.4)),
                    initial_pool_ml = float(self.complication_config.get('initial_pool_ml', 4.2)),
                    splatter = float(self.complication_config.get('splatter', 0.0)),
                    pos = self.complication_config.get('pos', None),
                )
        d0, d1 = self.sim.instrument_state(0), self.sim.instrument_state(1)
        self._inst_pos, self._inst_quat = sync_commanded_poses(self._inst_pos, self._inst_quat, (d0, d1), self.arm_config)
        tel = self.sim.telemetry()
        self._ecm_rig.step(tel['time'], focus_point = 0.5 * (d0['tip'] + d1['tip']))
        obs = self._get_obs(d0, d1, tel)

        d_hemo = max(0, tel['hemostasis_count'] - self._prev_hemostasis)
        d_wash = max(0, tel['lens_wash_count'] - self._prev_lens_wash)
        self._prev_hemostasis = tel['hemostasis_count']
        self._prev_lens_wash = tel['lens_wash_count']

        is_success = bool(tel['procedure_complete'])
        any_inj = tel['bowel_injured'] or tel['epigastric_injured']
        reward = (
            10.0 * float(is_success)
            + 0.8 * float(d_hemo)
            + 0.3 * float(d_wash)
            - 2.5 * float(any_inj)
            - 0.5 * (tel['blood_loss_ml'] + tel['enteric_leak_ml'])
            - 0.2 * tel['tissue_tears']
            - 0.02 * float(tel['active_bleeders'])
        )
        info: dict[str, Any] = {
            'is_success': is_success,
            'telemetry': tel,
            'arm_telemetry': build_arm_telemetry(d0, d1),
            'ecm_pose': self._ecm_rig.telemetry(),
            'physiology': self.sim.physiology_state(),
            'right_tool': self._right_tool,
        }
        return obs, float(reward), is_success, self._step_count >= self.max_steps, info

    def render(self) -> np.ndarray:
        cam = default_ventral_cameras(self.sim, width = self.render_size[0], height = self.render_size[1], ecm_rig = self._ecm_rig)['endo_main']
        return render_ventral_camera(self.sim, cam)

    def render_multiview(self) -> dict[str, np.ndarray]:
        cams = srt_ventral_cameras(
            self.sim, width = self.render_size[0], height = self.render_size[1],
            wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
        keys = list(cams.keys())
        imgs = self.sim.render_cameras([cams[k] for k in keys])
        return {k: imgs[i] for i, k in enumerate(keys)}

    def render_quad(self, hud_lines: list[str] | None = None, *, rig: str = 'diagnostic') -> np.ndarray:
        return render_ventral_quad(
            self.sim, panel_w = self.render_size[0], panel_h = self.render_size[1],
            hud_lines = hud_lines, rig = rig, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
