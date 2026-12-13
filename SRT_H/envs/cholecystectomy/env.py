"""Laparoscopic Cholecystectomy (Gallbladder Removal) Gymnasium environment for SRT-H."""

from __future__ import annotations

from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from SRT_H.envs.cholecystectomy.engine import (
    CholeConfig,
    CholeSim,
    TOOL_CLIP_APPLIER,
    TOOL_DISSECTOR,
    TOOL_SCISSORS,
)
from SRT_H.envs.cholecystectomy.render import default_chole_cameras, render_chole_camera, render_chole_quad, srt_chole_cameras
from SRT_H.envs.common import (
    SRT_CAMERA_NAMES,
    VALID_OBS_MODES,
    build_obs_space,
    build_proprio_joint,
    build_sensor_tactile,
    decode_bimanual_action,
    encode_bimanual_action,
    quat_from_axis_angle,
    quat_from_z_dir,
    quat_normalize,
    quat_rotate,
    quat_to_rot6d,
    render_obs_views,
)

CHOLE_PHASES: list[str] = [
    'grasp and retract gallbladder infundibulum',
    'dissect Calot triangle fascia to expose vessels',
    'apply first proximal clip to cystic duct',
    'apply second proximal clip to cystic duct',
    'apply distal clip to cystic duct',
    'cut cystic duct between clips',
    'apply first proximal clip to cystic artery',
    'apply second proximal clip to cystic artery',
    'apply distal clip to cystic artery',
    'cut cystic artery between clips',
    'dissect gallbladder off liver bed',
    'extract freed gallbladder from liver bed',
]

CHOLE_CORRECTIVE_COMMANDS: list[str] = [
    'reposition clip applier cleanly onto cystic duct',
    'reposition scissors midway between proximal and distal clips',
    'retract gallbladder gently away from common bile duct',
]

PHASE_TO_RIGHT_TOOL: dict[int, int] = {
    0: TOOL_DISSECTOR, 1: TOOL_DISSECTOR,
    2: TOOL_CLIP_APPLIER, 3: TOOL_CLIP_APPLIER, 4: TOOL_CLIP_APPLIER,
    5: TOOL_SCISSORS,
    6: TOOL_CLIP_APPLIER, 7: TOOL_CLIP_APPLIER, 8: TOOL_CLIP_APPLIER,
    9: TOOL_SCISSORS, 10: TOOL_SCISSORS, 11: TOOL_SCISSORS,
}


class CholecystectomyEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(
        self,
        config: CholeConfig | None = None,
        max_steps: int = 380,
        render_size: tuple[int, int] = (320, 240),
        pos_step_scale: float = 0.0040,
        randomize_scale: float = 0.0025,
        obs_mode: str = 'state',
        obs_image_size: tuple[int, int] = (84, 84),
        camera_names: tuple[str, ...] = SRT_CAMERA_NAMES,
        include_depth: bool = False,
        include_seg: bool = False,
    ):
        super().__init__()
        assert obs_mode in VALID_OBS_MODES, f'invalid obs_mode `{obs_mode}`, expected one of {VALID_OBS_MODES}'
        self.sim = CholeSim(config or CholeConfig())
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
        self.num_right_tools = 3
        self.privileged_state_slice = slice(24, None)
        self.joint_dim = self.proprio_base_dim + self.num_right_tools if obs_mode == 'pixels' else 68
        self.tactile_dim = 18
        self.action_space = spaces.Box(-1.0, 1.0, shape = (20,), dtype = np.float32)
        self.observation_space = build_obs_space(
            self.joint_dim, self.tactile_dim,
            obs_mode = obs_mode, obs_image_size = self.obs_image_size,
            num_views = len(self.camera_names), include_depth = self.include_depth, include_seg = self.include_seg,
        )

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
        off = self.rng.uniform(-self.randomize_scale, self.randomize_scale, size = 3)
        off[1] *= 0.5
        self._anatomy_offset = off
        self.sim.init_anatomy(
            offset = (float(off[0]), float(off[1]), float(off[2])),
            duct_z_jitter = float(self.rng.uniform(-0.4 * self.randomize_scale, 0.4 * self.randomize_scale)),
            artery_z_jitter = float(self.rng.uniform(-0.4 * self.randomize_scale, 0.4 * self.randomize_scale)),
            gb_scale = float(1.0 + self.rng.uniform(-0.04, 0.04) * float(self.randomize_scale > 0)),
        )

        q_left = quat_from_z_dir(np.array([-0.60, 0.72, -0.35]))
        q_right = quat_from_axis_angle([1.0, 0.0, 0.0], -np.deg2rad(68.0))
        _, neck = self.sim.gb_com_and_neck()
        p_left = (neck + np.array([0.012, -0.014, 0.008])) - quat_rotate(q_left, np.array([0.0, 0.0, 0.013]))
        p_right = (np.array([-0.012, -0.014, 0.015]) + off) - quat_rotate(q_right, np.array([0.0, 0.0, 0.013]))

        self._set_inst_immediate(0, p_left, q_left, 1.0, 0)
        self._set_inst_immediate(1, p_right, q_right, 1.0, TOOL_DISSECTOR)
        self.sim.step(4)

    def compute_relative_action(self, left_target, right_target) -> np.ndarray:
        return encode_bimanual_action(self._inst_pos, self._inst_quat, left_target, right_target, self.pos_step_scale)

    def _all_cameras(self, width: int, height: int):
        cams = default_chole_cameras(self.sim, width = width, height = height)
        cams.update(srt_chole_cameras(self.sim, width = width, height = height))
        return cams

    def _render_obs_views(self) -> dict[str, np.ndarray]:
        w, h = self.obs_image_size
        return render_obs_views(
            self.sim, self._all_cameras(w, h), self.camera_names,
            include_depth = self.include_depth, include_seg = self.include_seg,
        )

    def _get_obs(self, d0: dict | None = None, d1: dict | None = None, tel: dict | None = None) -> dict[str, np.ndarray]:
        d0 = self.sim.instrument_state(0) if d0 is None else d0
        d1 = self.sim.instrument_state(1) if d1 is None else d1
        tool_oh = np.zeros(3, dtype = np.float64)
        tool_oh[min(2, max(0, self._right_tool))] = 1.0

        if self.obs_mode == 'pixels':
            joint = build_proprio_joint(d0, d1, self._inst_jaw[0], self._inst_jaw[1], tool_oh)
            tactile = build_sensor_tactile(d0, d1, self.sim.jaw_state(0), self.sim.jaw_state(1))
            obs = {'joint_state': joint, 'tactile': tactile}
            obs.update(self._render_obs_views())
            return obs

        tel = self.sim.telemetry() if tel is None else tel
        gb_com, gb_neck = self.sim.gb_com_and_neck()
        duct = self.sim.vessel_state(1)['pos']
        art = self.sim.vessel_state(2)['pos']
        kp = [4, 7, 10, 12]

        calot_frac = tel['calot_fibers_intact'] / max(1, tel['calot_fibers_total'])
        bed_frac = tel['bed_fibers_intact'] / max(1, tel['bed_fibers_total'])

        fibs = self.sim.fibers()
        calot_mask = fibs['intact'] & (fibs['kind'] == 0)
        bed_mask = fibs['intact'] & (fibs['kind'] == 1)
        active_mask = calot_mask if np.any(calot_mask) else bed_mask
        if np.any(active_mask):
            mids = fibs['ab'][active_mask].mean(axis = 1)
            fiber_tgt = mids[int(np.argmin(mids[:, 0]))]
        else:
            fiber_tgt = 0.5 * (duct[7] + art[7])

        progress = np.array([
            calot_frac, min(1.0, tel['duct_clips'] / 3.0), float(tel['duct_cut']),
            min(1.0, tel['artery_clips'] / 3.0), float(tel['artery_cut']), bed_frac,
            np.clip(tel['gb_retraction_mm'] / 15.0, 0.0, 2.0),
            np.clip(tel['gb_extraction_mm'] / 20.0, 0.0, 2.0),
        ], dtype = np.float64)

        joint = np.concatenate([
            d0['pos'], quat_to_rot6d(d0['quat']), [self._inst_jaw[0], float(tel['left_grasping'])],
            d1['pos'], quat_to_rot6d(d1['quat']), [self._inst_jaw[1]], tool_oh,
            gb_com - d0['tip'], gb_neck - d0['tip'],
            gb_com - d1['tip'], fiber_tgt - d1['tip'],
            (duct[kp] - d1['tip'][None, :]).reshape(-1),
            (art[kp] - d1['tip'][None, :]).reshape(-1),
            progress,
        ]).astype(np.float32)

        tactile = np.concatenate([
            d0['force'], d0['torque'], d1['force'], d1['torque'],
            [tel['max_gb_stress'], tel['blood_loss_ml'], tel['bile_leak_ml'], float(tel['cbd_injured']), calot_frac, bed_frac],
        ]).astype(np.float32)

        obs = {'joint_state': joint, 'tactile': tactile}
        if self.obs_mode == 'state_pixels':
            obs.update(self._render_obs_views())
        return obs

    def reset(self, *, seed: int | None = None, options: dict | None = None):
        super().reset(seed = seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self._step_count = 0
        self._reset_scene()
        return self._get_obs(), {'is_success': False, 'telemetry': self.sim.telemetry(), 'phase': CHOLE_PHASES[0]}

    def step(self, action: np.ndarray, *, right_tool: int | None = None):
        if right_tool is not None:
            self._right_tool = int(right_tool)

        targets = decode_bimanual_action(
            action, self._inst_pos, self._inst_quat, self.pos_step_scale,
            [-0.08, -0.06, -0.02], [0.09, 0.06, 0.09],
        )
        for arm, (new_p, new_q, jaw) in enumerate(targets):
            self._inst_pos[arm], self._inst_quat[arm], self._inst_jaw[arm] = new_p, new_q, jaw
            self.sim.set_instrument_target(arm, new_p, new_q, jaw, 0 if arm == 0 else self._right_tool)

        self.sim.step(1)
        d0, d1 = self.sim.instrument_state(0), self.sim.instrument_state(1)
        self._inst_pos = [d0['pos'].copy(), d1['pos'].copy()]
        self._inst_quat = [d0['quat'].copy(), d1['quat'].copy()]
        self._step_count += 1
        tel = self.sim.telemetry()
        obs = self._get_obs(d0, d1, tel)

        is_success = bool(tel['procedure_complete'])
        reward = 10.0 * float(is_success) - 2.0 * float(tel['cbd_injured']) - 0.5 * tel['blood_loss_ml'] - 0.3 * tel['bile_leak_ml'] - 0.2 * tel['tissue_tears']
        info: dict[str, Any] = {'is_success': is_success, 'telemetry': tel, 'right_tool': self._right_tool}
        return obs, float(reward), is_success, self._step_count >= self.max_steps, info

    def render(self) -> np.ndarray:
        cam = default_chole_cameras(self.sim, width = self.render_size[0], height = self.render_size[1])['endo_main']
        return render_chole_camera(self.sim, cam)

    def render_multiview(self) -> dict[str, np.ndarray]:
        cams = srt_chole_cameras(self.sim, width = self.render_size[0], height = self.render_size[1])
        keys = list(cams.keys())
        imgs = self.sim.render_cameras([cams[k] for k in keys])
        return {k: imgs[i] for i, k in enumerate(keys)}

    def render_quad(self, hud_lines: list[str] | None = None, *, rig: str = 'diagnostic') -> np.ndarray:
        return render_chole_quad(self.sim, panel_w = self.render_size[0], panel_h = self.render_size[1], hud_lines = hud_lines, rig = rig)
