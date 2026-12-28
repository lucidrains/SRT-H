"""Laparoscopic TAPP Inguinal Hernia Repair Gymnasium environment for SRT-H."""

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
from SRT_H.envs.inguinal_hernia.engine import (
    HerniaConfig,
    HerniaSim,
    TOOL_DISSECTOR,
    TOOL_SCISSORS,
    TOOL_SUCTION_IRRIGATOR,
    TOOL_TACKER,
    VALID_HERNIA_TYPES,
)
from SRT_H.envs.inguinal_hernia.render import (
    default_hernia_cameras,
    render_hernia_camera,
    render_hernia_quad,
    srt_hernia_cameras,
)

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# constants

HERNIA_PHASES: list[str] = [
    'grasp superior peritoneal flap edge',
    'incise and peel peritoneal flap to expose space',
    'grasp herniated sac for gentle traction',
    'dissect sac neck adhesions from cord structures',
    'reduce hernia sac cleanly out of defect',
    'grasp medial mesh edge and position over defect',
    'uncurl and flatten mesh laterally across orifice',
    'tack mesh safely to Cooper ligament',
    'tack mesh to medial superior rectus fascia',
    'tack mesh to lateral superior transversalis fascia',
    'reapproximate peritoneal flap over surgical mesh',
    'tack peritoneal flap closed to cover mesh',
]

HERNIA_CORRECTIVE_COMMANDS: list[str] = [
    'aspirate pooled blood and irrigate preperitoneal space',
    'apply direct tip tamponade to active preperitoneal bleeder',
    'wash blood splatter from laparoscope lens',
    'stay out of the triangle of doom near external iliac vessels',
    'never fire tacks inferiorly in the triangle of pain near inguinal nerves',
    'keep superior tacks clear of inferior epigastric vessels',
]

CORRECTIVE_TO_RIGHT_TOOL: dict[int, int] = {
    0: TOOL_SUCTION_IRRIGATOR,
    1: TOOL_SUCTION_IRRIGATOR,
    2: TOOL_SUCTION_IRRIGATOR,
    3: TOOL_TACKER,
    4: TOOL_TACKER,
    5: TOOL_TACKER,
}

COMPLICATION_PRESETS: dict[str, dict[str, Any] | None] = {
    'none': None,
    'preperitoneal_bleed': dict(kind = 'preperitoneal_bleed', trigger_step = 48, rate_ml_s = 2.4, initial_pool_ml = 4.2, splatter = 0.0),
    'splatter_bleed': dict(kind = 'preperitoneal_bleed', trigger_step = 48, rate_ml_s = 2.4, initial_pool_ml = 4.6, splatter = 0.65),
}

PHASE_TO_RIGHT_TOOL: dict[int, int] = {
    0: TOOL_DISSECTOR,
    1: TOOL_SCISSORS,
    2: TOOL_DISSECTOR,
    3: TOOL_DISSECTOR,
    4: TOOL_DISSECTOR,
    5: TOOL_DISSECTOR,
    6: TOOL_DISSECTOR,
    7: TOOL_TACKER,
    8: TOOL_TACKER,
    9: TOOL_TACKER,
    10: TOOL_DISSECTOR,
    11: TOOL_TACKER,
}

# Anatomical TAPP abdominal trocar RCM port locations (m) and nominal insertion axes
# (symmetric lateral ports triangulated cranio-caudally to prevent Phase 11 shaft clash)
DEFAULT_PORTS: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((-0.062, -0.106, -0.014), (0.37, 0.83, 0.42)),
    ((0.062, -0.106, 0.048), (-0.38, 0.90, -0.23)),
)

# env

class InguinalHerniaEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(
        self,
        config: HerniaConfig | None = None,
        max_steps: int = 460,
        render_size: tuple[int, int] = (320, 240),
        pos_step_scale: float = 0.0042,
        randomize_scale: float = 0.0022,
        hernia_type: str = 'indirect',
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
        assert hernia_type in VALID_HERNIA_TYPES, f'invalid hernia_type `{hernia_type}`, expected one of {VALID_HERNIA_TYPES}'
        assert action_frame in VALID_ACTION_FRAMES, f'invalid action_frame `{action_frame}`, expected one of {VALID_ACTION_FRAMES}'
        cfg = default(config, HerniaConfig())
        if exists(cloth_backend):
            cfg = HerniaConfig(
                dt = cfg.dt, substeps = cfg.substeps, solver_iters = cfg.solver_iters,
                gravity = cfg.gravity, sac_tear_force = cfg.sac_tear_force,
                cloth_backend = cloth_backend, nedo_device = cfg.nedo_device,
            )
        self.sim = HerniaSim(cfg)
        self.arm_config = resolve_arm_config(arm_config)
        self.optics_config = resolve_optics_config(optics_config, self.arm_config)
        self.appearance_config = resolve_appearance_config(appearance_config)
        self.physiology_config = resolve_physiology_config(physiology_config)
        self.ecm_config = resolve_ecm_config(ecm_config)
        self.action_frame = action_frame
        self._ecm_rig = EcmRig(
            (0.002, -0.102, 0.039), (0.002, 0.014, 0.028),
            baseline_m = 0.010, fov_deg = 47.0, cfg = self.ecm_config,
        )
        self._tactile_sensor = TactileSensorModel(self.arm_config)
        self._wrist_cam_jitters: list[dict[str, np.ndarray]] | None = None
        self.max_steps = max_steps
        self.render_size = render_size
        self.pos_step_scale = pos_step_scale
        self.randomize_scale = randomize_scale
        self.hernia_type = hernia_type
        self._episode_hernia_type = 'direct' if hernia_type == 'direct' else 'indirect'
        self.obs_mode = obs_mode
        self.obs_image_size = (int(obs_image_size[0]), int(obs_image_size[1]))
        self.camera_names = tuple(camera_names)
        self.include_depth = bool(include_depth)
        self.include_seg = bool(include_seg)
        self.rng = np.random.default_rng(0)

        self.proprio_base_dim = 20
        self.num_right_tools = 4
        self.privileged_state_slice = slice(26, None)
        self.joint_dim = self.proprio_base_dim + self.num_right_tools if obs_mode == 'pixels' else 82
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
        off[1] *= 0.45
        self._anatomy_offset = off

        self._episode_hernia_type = (
            'direct' if (self.hernia_type == 'direct' or (self.hernia_type == 'random' and self.rng.random() < 0.5))
            else 'indirect'
        )
        self.sim.init_anatomy(
            offset = tuple(float(x) for x in off),
            defect_x_jitter = float(self.rng.uniform(-0.45 * r, 0.45 * r)),
            defect_z_jitter = float(self.rng.uniform(-0.45 * r, 0.45 * r)),
            sac_scale = float(1.0 + self.rng.uniform(-0.04, 0.04) * float(r > 0)),
            hernia_type = self._episode_hernia_type,
        )
        self._wrist_cam_jitters = configure_sim_arms(
            self.sim, DEFAULT_PORTS, self.arm_config, self.rng, anatomy_offset = off,
        )
        self._tactile_sensor.reset(self.rng)
        configure_sim_optics(self.sim, self.optics_config, self.rng)
        configure_sim_appearance(self.sim, self.appearance_config, self.rng)
        configure_sim_physiology(self.sim, self.physiology_config, self.rng)
        self._ecm_rig.reset(self.rng, anatomy_offset = off)

        # Left grasper enters from medial-inferior trocar pointing anterior-laterally toward anterior wall (+y)
        # Right tool enters from lateral-inferior trocar pointing anterior-medially toward anterior wall (+y)
        q_left = quat_from_z_dir(np.array([0.36, 0.90, 0.24]))
        q_right = quat_from_z_dir(np.array([-0.28, 0.94, 0.18]))
        p_left = np.array([-0.026, -0.022, 0.032]) + off
        p_right = np.array([0.022, -0.024, 0.028]) + off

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
        cams = default_hernia_cameras(self.sim, width = width, height = height, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig)
        cams.update(srt_hernia_cameras(self.sim, width = width, height = height, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig, d0 = d0, d1 = d1))
        return cams

    def _render_obs_views(self, *, d0: dict | None = None, d1: dict | None = None) -> dict[str, np.ndarray]:
        w, h = self.obs_image_size
        if all(c in ('endo_left', 'endo_right', 'wrist_left', 'wrist_right') for c in self.camera_names):
            cams = srt_hernia_cameras(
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

        flap_frac = tel['flap_fibers_intact'] / max(1, tel['flap_fibers_total'])
        sac_frac = tel['sac_fibers_intact'] / max(1, tel['sac_fibers_total'])

        fibs = self.sim.fibers()
        flap_mask = fibs['intact'] & (fibs['kind'] == 0)
        sac_mask = fibs['intact'] & (fibs['kind'] == 1)
        if np.any(flap_mask):
            mids = fibs['ab'][flap_mask].mean(axis = 1)
            active_fib = mids[int(np.argmin(mids[:, 0]))]
        elif np.any(sac_mask):
            mids = fibs['ab'][sac_mask].mean(axis = 1)
            active_fib = mids[int(np.argmin(mids[:, 0]))]
        else:
            active_fib = lm['defect_center']

        bite_l = d0['pos'] + quat_rotate(d0['quat'], np.array([0.0, 0.0, 0.0085]))
        bite_r = d1['pos'] + quat_rotate(d1['quat'], np.array([0.0, 0.0, 0.0085]))
        barrel_r = d1['pos'] + quat_rotate(d1['quat'], np.array([0.0, 0.0, 0.0110]))

        off = self._anatomy_offset
        if not tel['tack_cooper']:
            active_tack = np.array([-0.021, 0.0120, 0.0165]) + off
        elif not tel['tack_medial_sup']:
            active_tack = np.array([-0.017, 0.0120, 0.0410]) + off
        elif not tel['tack_lateral_sup']:
            active_tack = np.array([0.019, 0.0120, 0.0415]) + off
        elif not tel['flap_med_tacked']:
            active_tack = np.array([-0.014, 0.0108, 0.0425]) + off
        else:
            active_tack = np.array([0.018, 0.0108, 0.0420]) + off

        progress = np.array([
            flap_frac,
            tel['flap_peel_frac'],
            sac_frac,
            np.clip(tel['sac_retraction_mm'] / 12.0, 0.0, 2.0),
            float(tel['sac_reduced']),
            tel['mesh_spread_frac'],
            tel['defect_coverage_frac'],
            float(tel['mesh_positioned']),
            float(tel['tack_cooper']),
            float(tel['tack_medial_sup']),
            float(tel['tack_lateral_sup']),
            tel['flap_reapprox_frac'],
            float(tel['flap_med_tacked']),
            float(tel['flap_lat_tacked']),
        ], dtype = np.float64)

        fl = self.sim.fluid_state()
        pool_rel = (fl['pool_pos'] - d1['tip']) if fl['has_pool'] else np.zeros(3, dtype = np.float64)
        bleeder_rel = (fl['bleeder_pos'] - d1['tip']) if fl['has_bleeder'] else np.zeros(3, dtype = np.float64)
        fluid_flags = np.array([
            np.clip(tel['blood_pool_ml'] / 5.0, 0.0, 2.5),
            float(tel['active_bleeders'] > 0),
            tel['lens_splatter'],
        ], dtype = np.float64)

        joint = np.concatenate([
            d0['pos'], quat_to_rot6d(d0['quat']), [self._inst_jaw[0], float(tel['left_grasp_target']) / 3.0],
            d1['pos'], quat_to_rot6d(d1['quat']), [self._inst_jaw[1]], tool_oh, [float(tel['right_grasp_target']) / 3.0],
            lm['defect_center'] - bite_l,
            lm['sac_com'] - bite_l,
            lm['perit_top'] - bite_l,
            lm['mesh_medial'] - bite_l,
            lm['mesh_lateral'] - bite_r,
            active_fib - bite_r,
            active_tack - barrel_r,
            lm['cooper_center'] - barrel_r,
            lm['mesh_medial_sup'] - barrel_r,
            lm['mesh_lateral_sup'] - barrel_r,
            lm['perit_top'] - barrel_r,
            progress,
            pool_rel, bleeder_rel, fluid_flags,
        ]).astype(np.float32)

        any_inj = float(tel['iliac_injured'] or tel['nerve_injured'] or tel['epigastric_injured'] or tel['cord_injured'])
        tactile = np.concatenate([
            d0['force'], d0['torque'], d1['force'], d1['torque'],
            [
                tel['max_sac_stress'], tel['blood_loss_ml'], any_inj,
                tel['mesh_spread_frac'], tel['defect_coverage_frac'], tel['flap_reapprox_frac'],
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
            'phase': HERNIA_PHASES[0],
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
            trig = int(self.complication_config.get('trigger_step', 48))
            if self._step_count >= trig:
                self._complication_triggered = True
                self.sim.inject_complication(
                    self.complication_config.get('kind', 'preperitoneal_bleed'),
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
        any_inj = tel['iliac_injured'] or tel['nerve_injured'] or tel['epigastric_injured'] or tel['cord_injured']
        reward = (
            10.0 * float(is_success)
            + 0.8 * float(d_hemo)
            + 0.3 * float(d_wash)
            - 2.5 * float(any_inj)
            - 0.5 * tel['blood_loss_ml']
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
        cam = default_hernia_cameras(self.sim, width = self.render_size[0], height = self.render_size[1], ecm_rig = self._ecm_rig)['endo_main']
        return render_hernia_camera(self.sim, cam)

    def render_multiview(self) -> dict[str, np.ndarray]:
        cams = srt_hernia_cameras(
            self.sim, width = self.render_size[0], height = self.render_size[1],
            wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
        keys = list(cams.keys())
        imgs = self.sim.render_cameras([cams[k] for k in keys])
        return {k: imgs[i] for i, k in enumerate(keys)}

    def render_quad(self, hud_lines: list[str] | None = None, *, rig: str = 'diagnostic') -> np.ndarray:
        return render_hernia_quad(
            self.sim, panel_w = self.render_size[0], panel_h = self.render_size[1],
            hud_lines = hud_lines, rig = rig, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
