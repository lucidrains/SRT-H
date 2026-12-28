from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from SRT_H.envs.appendectomy.engine import (
    AppendConfig,
    AppendSim,
    TOOL_CAUTERY,
    TOOL_DISSECTOR,
    TOOL_ENDOLOOP,
    TOOL_SCISSORS,
    TOOL_SUCTION_IRRIGATOR,
    VALID_APPEND_VARIANTS,
)
from SRT_H.envs.appendectomy.render import default_append_cameras, render_append_camera, render_append_quad, srt_append_cameras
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
    quat_from_axis_angle,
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

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# constants

APPEND_PHASES: list[str] = [
    'grasp and elevate appendix tip',
    'create mesoappendix window at base',
    'coagulate proximal appendiceal artery',
    'coagulate distal appendiceal artery',
    'divide coagulated appendiceal artery',
    'divide remaining mesoappendix leaf',
    'place first proximal endoloop on appendix base',
    'place second proximal endoloop on appendix base',
    'place distal endoloop on appendix base',
    'divide appendix base between endoloops',
    'insert freed appendix into endobag',
    'cinch endobag drawstring and extract specimen',
]

APPEND_CORRECTIVE_COMMANDS: list[str] = [
    'aspirate pooled blood and irrigate surgical field',
    'coagulate active mesoappendix bleeder with bipolar cautery',
    'wash blood splatter from laparoscope lens',
    'keep bipolar cautery away from cecal wall',
    'center endoloop cleanly around appendiceal base',
    'guide detached appendix straight into endobag mouth',
]

CORRECTIVE_TO_RIGHT_TOOL: dict[int, int] = {
    0: TOOL_SUCTION_IRRIGATOR,
    1: TOOL_CAUTERY,
    2: TOOL_SUCTION_IRRIGATOR,
    3: TOOL_CAUTERY,
    4: TOOL_ENDOLOOP,
    5: TOOL_DISSECTOR,
}

COMPLICATION_PRESETS: dict[str, dict[str, Any] | None] = {
    'none': None,
    'meso_bleed': dict(kind = 'meso_bleed', trigger_step = 70, rate_ml_s = 2.6, initial_pool_ml = 4.2, splatter = 0.0),
    'splatter_bleed': dict(kind = 'meso_bleed', trigger_step = 70, rate_ml_s = 2.6, initial_pool_ml = 4.6, splatter = 0.65),
    'enteric_spill': dict(kind = 'enteric_spill', trigger_step = 70, rate_ml_s = 0.0, initial_pool_ml = 4.0, splatter = 0.0),
}

PHASE_TO_RIGHT_TOOL: dict[int, int] = {
    0: TOOL_DISSECTOR, 1: TOOL_DISSECTOR,
    2: TOOL_CAUTERY, 3: TOOL_CAUTERY,
    4: TOOL_SCISSORS, 5: TOOL_SCISSORS,
    6: TOOL_ENDOLOOP, 7: TOOL_ENDOLOOP, 8: TOOL_ENDOLOOP,
    9: TOOL_SCISSORS,
    10: TOOL_DISSECTOR, 11: TOOL_DISSECTOR,
}

# Anatomical RLQ laparoscopic trocar RCM port locations (m) and nominal insertion axes
DEFAULT_PORTS: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((0.095, -0.098, 0.082), (-0.55, 0.72, -0.42)),
    ((-0.008, -0.112, -0.018), (0.05, 0.94, 0.33)),
)

# env

class AppendectomyEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(
        self,
        config: AppendConfig | None = None,
        max_steps: int = 440,
        render_size: tuple[int, int] = (320, 240),
        pos_step_scale: float = 0.0040,
        randomize_scale: float = 0.0025,
        anatomy_variant: str = 'classic',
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
    ):
        super().__init__()
        assert obs_mode in VALID_OBS_MODES, f'invalid obs_mode `{obs_mode}`, expected one of {VALID_OBS_MODES}'
        assert anatomy_variant in VALID_APPEND_VARIANTS, f'invalid anatomy_variant `{anatomy_variant}`, expected one of {VALID_APPEND_VARIANTS}'
        assert action_frame in VALID_ACTION_FRAMES, f'invalid action_frame `{action_frame}`, expected one of {VALID_ACTION_FRAMES}'
        self.sim = AppendSim(default(config, AppendConfig()))
        self.arm_config = resolve_arm_config(arm_config)
        self.optics_config = resolve_optics_config(optics_config, self.arm_config)
        self.appearance_config = resolve_appearance_config(appearance_config)
        self.physiology_config = resolve_physiology_config(physiology_config)
        self.ecm_config = resolve_ecm_config(ecm_config)
        self.action_frame = action_frame
        self._ecm_rig = EcmRig(
            (0.008, -0.106, 0.052), (0.008, 0.004, 0.037),
            baseline_m = 0.010, fov_deg = 45.0, cfg = self.ecm_config,
        )
        self._tactile_sensor = TactileSensorModel(self.arm_config)
        self._wrist_cam_jitters: list[dict[str, np.ndarray]] | None = None
        self.max_steps = max_steps
        self.render_size = render_size
        self.pos_step_scale = pos_step_scale
        self.randomize_scale = randomize_scale
        self.anatomy_variant = anatomy_variant
        self._episode_anatomy_variant = 'classic' if anatomy_variant == 'random' else anatomy_variant
        self.obs_mode = obs_mode
        self.obs_image_size = (int(obs_image_size[0]), int(obs_image_size[1]))
        self.camera_names = tuple(camera_names)
        self.include_depth = bool(include_depth)
        self.include_seg = bool(include_seg)
        self.rng = np.random.default_rng(0)

        self.proprio_base_dim = 20
        self.num_right_tools = 5
        self.privileged_state_slice = slice(26, None)
        self.joint_dim = self.proprio_base_dim + self.num_right_tools if obs_mode == 'pixels' else 91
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
        self._app_grasp_rest = np.array([0.032, 0.0015, 0.031], dtype = np.float64)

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
        off = self.rng.uniform(-self.randomize_scale, self.randomize_scale, size = 3)
        off[1] *= 0.5
        self._anatomy_offset = off
        r = self.randomize_scale
        if self.anatomy_variant == 'random':
            self._episode_anatomy_variant = ('classic', 'retrocecal', 'pelvic')[int(self.rng.integers(0, 3))]
        else:
            self._episode_anatomy_variant = self.anatomy_variant

        self.sim.init_anatomy(
            offset = tuple(float(x) for x in off),
            base_z_jitter = float(self.rng.uniform(-0.35 * r, 0.35 * r)),
            artery_z_jitter = float(self.rng.uniform(-0.35 * r, 0.35 * r)),
            app_scale = float(1.0 + self.rng.uniform(-0.04, 0.04) * float(r > 0)),
            bag_x_jitter = float(self.rng.uniform(-0.5 * r, 0.5 * r)),
            bag_z_jitter = float(self.rng.uniform(-0.4 * r, 0.4 * r)),
            anatomy_variant = self._episode_anatomy_variant,
        )
        self._wrist_cam_jitters = configure_sim_arms(
            self.sim, DEFAULT_PORTS, self.arm_config, self.rng, anatomy_offset = off,
        )
        self._tactile_sensor.reset(self.rng)
        configure_sim_optics(self.sim, self.optics_config, self.rng)
        configure_sim_appearance(self.sim, self.appearance_config, self.rng)
        configure_sim_physiology(self.sim, self.physiology_config, self.rng)
        self._ecm_rig.reset(self.rng, anatomy_offset = off)

        q_left = quat_from_z_dir(np.array([-0.55, 0.72, -0.42]))
        q_right = quat_from_axis_angle([1.0, 0.0, 0.0], -np.deg2rad(68.0))
        app_com, app_tip, _ = self.sim.appendix_pose()
        grasp_init = 0.55 * app_com + 0.45 * app_tip
        self._app_grasp_rest = grasp_init.copy()
        if self._episode_anatomy_variant == 'classic':
            p_left = (grasp_init + np.array([0.010, -0.014, 0.008])) - quat_rotate(q_left, np.array([0.0, 0.0, 0.013]))
        else:
            # Variant-invariant neutral staging pose matching classic home so visual policies cannot cheat via proprioception
            p_left = (np.array([0.042, -0.0125, 0.039]) + off) - quat_rotate(q_left, np.array([0.0, 0.0, 0.013]))
        p_right = (np.array([-0.004, -0.016, 0.015]) + off) - quat_rotate(q_right, np.array([0.0, 0.0, 0.013]))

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
        cams = default_append_cameras(self.sim, width = width, height = height, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig)
        cams.update(srt_append_cameras(self.sim, width = width, height = height, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig, d0 = d0, d1 = d1))
        return cams

    def _render_obs_views(self, *, d0: dict | None = None, d1: dict | None = None) -> dict[str, np.ndarray]:
        w, h = self.obs_image_size
        if all(c in ('endo_left', 'endo_right', 'wrist_left', 'wrist_right') for c in self.camera_names):
            cams = srt_append_cameras(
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
        d0 = self.sim.instrument_state(0) if d0 is None else d0
        d1 = self.sim.instrument_state(1) if d1 is None else d1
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

        tel = self.sim.telemetry() if tel is None else tel
        app_com, app_tip, _ = self.sim.appendix_pose()
        bag = self.sim.endobag_state()
        base_pts = self.sim.vessel_state(1)['pos']
        art_pts = self.sim.vessel_state(2)['pos']

        win_frac = tel['window_fibers_intact'] / max(1, tel['window_fibers_total'])
        leaf_frac = tel['leaf_fibers_intact'] / max(1, tel['leaf_fibers_total'])

        fibs = self.sim.fibers()
        win_mask = fibs['intact'] & (fibs['kind'] == 0)
        if np.any(win_mask):
            w_mids = fibs['ab'][win_mask].mean(axis = 1)
            win_pt = w_mids[int(np.argmin(w_mids[:, 0]))]
        else:
            win_pt = 0.5 * (base_pts[7] + art_pts[7])

        leaf_mask = fibs['intact'] & (fibs['kind'] == 1)
        if np.any(leaf_mask):
            mids = fibs['ab'][leaf_mask].mean(axis = 1)
            leaf_pt = mids[int(np.argmin(mids[:, 0]))]
        else:
            leaf_pt = app_com

        progress = np.array([
            win_frac,
            float(tel['artery_prox_sealed']),
            float(tel['artery_dist_sealed']),
            float(tel['artery_cut']),
            leaf_frac,
            min(1.0, tel['base_loops'] / 3.0),
            float(tel['base_cut']),
            float(tel['appendix_in_bag']),
            float(tel['bag_closed']),
            np.clip(tel['bag_extraction_mm'] / 12.0, 0.0, 2.0),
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
            d0['pos'], quat_to_rot6d(d0['quat']), [self._inst_jaw[0], float(tel['left_grasping'])],
            d1['pos'], quat_to_rot6d(d1['quat']), [self._inst_jaw[1]], tool_oh, [float(tel['right_grasping_bag'])],
            app_com - d0['tip'], app_tip - d0['tip'],
            app_com - d1['tip'], leaf_pt - d1['tip'],
            bag['interior_pos'] - app_com, bag['tab_pos'] - d1['tip'],
            win_pt - d1['tip'],
            (base_pts[[4, 7, 10, 12]] - d1['tip'][None, :]).reshape(-1),
            (art_pts[[5, 8, 9, 11]] - d1['tip'][None, :]).reshape(-1),
            progress,
            pool_rel, bleeder_rel, fluid_flags,
        ]).astype(np.float32)

        tactile = np.concatenate([
            d0['force'], d0['torque'], d1['force'], d1['torque'],
            [
                tel['max_app_stress'], tel['blood_loss_ml'], tel['enteric_leak_ml'],
                float(tel['cecum_injured'] or tel['ileocolic_injured']),
                np.clip((tel['peak_artery_temp_c'] - 37.0) / 60.0, 0.0, 1.5),
                tel['bag_closure'],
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
            'phase': APPEND_PHASES[0],
            'anatomy_variant': self._episode_anatomy_variant,
        }

    def step(self, action: np.ndarray, *, right_tool: int | None = None):
        if exists(right_tool):
            self._right_tool = int(right_tool)

        targets = decode_bimanual_action(
            action, self._inst_pos, self._inst_quat, self.pos_step_scale,
            [-0.08, -0.06, -0.02], [0.09, 0.06, 0.10],
            action_frame = self.action_frame,
            camera_rotmat = self._ecm_rig.frame_rotmat() if self.action_frame == 'camera' else None,
        )
        for arm, (new_p, new_q, jaw) in enumerate(targets):
            self._inst_pos[arm], self._inst_quat[arm], self._inst_jaw[arm] = new_p, new_q, jaw
            self.sim.set_instrument_target(arm, new_p, new_q, jaw, 0 if arm == 0 else self._right_tool)

        self.sim.step(1)
        self._step_count += 1
        if self.complication_config is not None and not self._complication_triggered:
            trig = int(self.complication_config.get('trigger_step', 70))
            if self._step_count >= trig:
                self._complication_triggered = True
                self.sim.inject_complication(
                    self.complication_config.get('kind', 'meso_bleed'),
                    rate_ml_s = float(self.complication_config.get('rate_ml_s', 2.6)),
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
        reward = (
            10.0 * float(is_success)
            + 0.8 * float(d_hemo)
            + 0.3 * float(d_wash)
            - 2.0 * float(tel['cecum_injured'] or tel['ileocolic_injured'])
            - 0.5 * tel['blood_loss_ml']
            - 0.4 * tel['enteric_leak_ml']
            - 0.2 * tel['tissue_tears']
            - 0.5 * tel['thermal_injuries']
            - 0.02 * float(tel['active_bleeders'])
        )
        info: dict[str, Any] = {
            'is_success': is_success,
            'telemetry': tel,
            'arm_telemetry': build_arm_telemetry(d0, d1),
            'ecm_pose': self._ecm_rig.telemetry(),
            'physiology': self.sim.physiology_state(),
            'right_tool': self._right_tool,
            'anatomy_variant': self._episode_anatomy_variant,
        }
        return obs, float(reward), is_success, self._step_count >= self.max_steps, info

    def render(self) -> np.ndarray:
        cam = default_append_cameras(self.sim, width = self.render_size[0], height = self.render_size[1], ecm_rig = self._ecm_rig)['endo_main']
        return render_append_camera(self.sim, cam)

    def render_multiview(self) -> dict[str, np.ndarray]:
        cams = srt_append_cameras(
            self.sim, width = self.render_size[0], height = self.render_size[1],
            wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
        keys = list(cams.keys())
        imgs = self.sim.render_cameras([cams[k] for k in keys])
        return {k: imgs[i] for i, k in enumerate(keys)}

    def render_quad(self, hud_lines: list[str] | None = None, *, rig: str = 'diagnostic') -> np.ndarray:
        return render_append_quad(
            self.sim, panel_w = self.render_size[0], panel_h = self.render_size[1],
            hud_lines = hud_lines, rig = rig, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
