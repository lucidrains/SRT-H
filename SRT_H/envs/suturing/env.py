"""Bimanual 20-D surgical suturing & knot-tying Gymnasium environment for SRT-H."""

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
    quat_from_axis_angle,
    quat_mul,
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
from SRT_H.envs.suturing.engine import SutureConfig, SutureSim
from SRT_H.envs.suturing.render import default_multiview_cameras, render_camera, render_multiview_quad
from SRT_H.envs.suturing.topology import classify_knot, shaft_wrap_count

# Trocar RCM ports for benchtop instrument-tie vs overhead curved-needle suturing
KNOT_TIE_PORTS: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((-0.015, -0.022, 0.120), (0.12, 0.18, -0.97)),
    ((0.130, -0.004, 0.022), (-0.99, 0.03, -0.02)),
)
NEEDLE_SUTURE_PORTS: tuple[tuple[tuple[float, float, float], tuple[float, float, float]], ...] = (
    ((-0.045, -0.072, 0.062), (0.36, 0.72, -0.59)),
    ((0.025, -0.076, 0.086), (-0.20, 0.68, -0.70)),
)


def _resample_polyline(pts: np.ndarray, n_pts: int) -> np.ndarray:
    s = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(pts, axis = 0), axis = -1))])
    s_new = np.linspace(0.0, s[-1], n_pts)
    return np.column_stack([np.interp(s_new, s, pts[:, k]) for k in range(3)])


class SuturingEnv(gym.Env):
    metadata = {'render_modes': ['rgb_array'], 'render_fps': 30}

    def __init__(
        self,
        task: str = 'full_suture',
        target_knot: str = 'overhand',
        config: SutureConfig | None = None,
        max_steps: int = 320,
        render_size: tuple[int, int] = (224, 224),
        pos_step_scale: float = 0.0035,
        randomize_scale: float = 0.0025,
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
    ):
        super().__init__()
        assert task in ('knot_tying', 'needle_drive', 'full_suture')
        assert obs_mode in VALID_OBS_MODES, f'invalid obs_mode `{obs_mode}`, expected one of {VALID_OBS_MODES}'
        assert action_frame in VALID_ACTION_FRAMES, f'invalid action_frame `{action_frame}`, expected one of {VALID_ACTION_FRAMES}'
        self.task = task
        self.target_knot = target_knot
        self.max_steps = max_steps
        self.render_size = render_size
        self.pos_step_scale = pos_step_scale
        self.randomize_scale = randomize_scale
        self.obs_mode = obs_mode
        self.obs_image_size = (int(obs_image_size[0]), int(obs_image_size[1]))
        self.camera_names = tuple(camera_names)
        self.include_depth = bool(include_depth)
        self.include_seg = bool(include_seg)
        self.arm_config = resolve_arm_config(arm_config)
        self.optics_config = resolve_optics_config(optics_config, self.arm_config)
        self.appearance_config = resolve_appearance_config(appearance_config)
        self.physiology_config = resolve_physiology_config(physiology_config)
        self.ecm_config = resolve_ecm_config(ecm_config)
        self.action_frame = action_frame
        self._ecm_rig = EcmRig(
            (0.0, -0.072, 0.056), (0.0, 0.0, 0.010),
            baseline_m = 0.008, fov_deg = 40.0, cfg = self.ecm_config,
        )
        self._tactile_sensor = TactileSensorModel(self.arm_config)
        self._wrist_cam_jitters: list[dict[str, np.ndarray]] | None = None

        if config is None and task == 'knot_tying':
            config = SutureConfig(
                dt = 1.0 / 60.0, substeps = 32, solver_iters = 4,
                gravity = (0.0, 0.0, -1.5), suture_radius = 0.00068, suture_total_mass = 0.0006,
                bend_stiffness = 7.0e-8, twist_stiffness = 6.0e-8, mu_s = 0.45, mu_d = 0.38, floor_z = -0.012,
            )
        self.sim = SutureSim(config or SutureConfig())
        self.rng = np.random.default_rng(0)

        self.proprio_base_dim = 20
        self.num_right_tools = 0
        self.privileged_state_slice = slice(22, None)
        self.joint_dim = self.proprio_base_dim if obs_mode == 'pixels' else 49
        self.tactile_dim = 18
        self.action_space = spaces.Box(-1.0, 1.0, shape = (20,), dtype = np.float32)
        self.observation_space = build_obs_space(
            self.joint_dim, self.tactile_dim,
            obs_mode = obs_mode, obs_image_size = self.obs_image_size,
            num_views = len(self.camera_names), include_depth = self.include_depth, include_seg = self.include_seg,
        )

        self._step_count = 0
        self._driver_pos = [np.zeros(3), np.zeros(3)]
        self._driver_quat = [np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])]
        self._driver_jaw = [1.0, 1.0]
        self._initial_wound_gap = 0.0
        self._phase_command = f'tie {target_knot}'
        self._bite_idx, self._tail_idx, self._work_idx = 14, 1, 62
        self._bite_pinned = self._tail_pinned = False
        self._scene_offset = np.zeros(3)
        self._peak_wraps = 0.0
        self._tail_grasped_once = False
        self._steps_since_release = 0

    def _reset_scene(self):
        self.sim.clear()
        self.sim.apply_config(self.sim.config)
        self._peak_wraps, self._tail_grasped_once, self._steps_since_release = 0.0, False, 0

        if self.task == 'knot_tying':
            jitter = self.rng.uniform(-self.randomize_scale, self.randomize_scale, size = 3)
            jitter[2] *= 0.6
            self._scene_offset = jitter
            tail_z_jit = float(self.rng.uniform(-0.6 * self.randomize_scale, 0.6 * self.randomize_scale))

            tail_pts = np.linspace([-0.024, 0.0, 0.020 + tail_z_jit], [-0.006, 0.0, 0.012], 15) + jitter[None, :]
            work_pts = np.linspace([-0.006, 0.0, 0.012], [+0.114, 0.0, 0.016], 66)[1:] + jitter[None, :]
            pts = _resample_polyline(np.vstack([tail_pts, work_pts]), 80)
            self.sim.init_suture(pts)

            self._bite_idx, self._tail_idx, self._work_idx = 14, 1, 62
            self.sim.set_suture_pinned(self._bite_idx, True)
            self.sim.set_suture_pinned(self._tail_idx, True)
            self._bite_pinned = self._tail_pinned = True

            q_right = quat_from_axis_angle([0, 1, 0], -np.pi / 2.0)
            q_left = quat_from_axis_angle([1, 0, 0], np.pi)
            r_jit = self.rng.uniform(-0.48 * self.randomize_scale, 0.48 * self.randomize_scale, size = 3)
            p_right = np.array([-0.002, 0.0, 0.020]) + jitter + r_jit - quat_rotate(q_right, np.array([0.0, 0.0, 0.012]))
            p_left = pts[self._work_idx] - quat_rotate(q_left, np.array([0.0, 0.0, 0.012]))

            self._wrist_cam_jitters = configure_sim_arms(
                self.sim, KNOT_TIE_PORTS, self.arm_config, self.rng, anatomy_offset = jitter,
            )
            self._tactile_sensor.reset(self.rng)
            configure_sim_optics(self.sim, self.optics_config, self.rng)
            configure_sim_appearance(self.sim, self.appearance_config, self.rng)
            configure_sim_physiology(self.sim, self.physiology_config, self.rng)
            self._ecm_rig.reset(self.rng, anatomy_offset = jitter)

            self._set_driver_immediate(0, p_left, q_left, 0.0)
            self._set_driver_immediate(1, p_right, q_right, 1.0)
            self.sim.set_driver(0, p_left, q_left, 0.0)
            self.sim.step(3)
            self._initial_wound_gap = 0.0
            self._phase_command = 'position working end beside right driver barrel'
        else:
            self.sim.init_wound_tissue(lip_width_x = 0.022, length_y = 0.032, height_z = 0.010, cleft_half_gap = 0.0025, nx = 4, ny = 4, nz = 2)
            self._initial_wound_gap = self.sim.wound_gap()
            self._bite_pinned = self._tail_pinned = False

            R_n, ang_n = 0.009, 0.75 * np.pi
            q_ndl = quat_mul(quat_from_axis_angle([0, 1, 0], np.deg2rad(-68.0) + float(self.rng.uniform(-0.04, 0.04))), quat_from_axis_angle([1, 0, 0], -np.pi / 2.0))
            com_off = np.array([R_n * np.sin(0.5 * ang_n) / (0.5 * ang_n), 0.0, 0.0])
            p_ndl = np.array([0.0, float(self.rng.uniform(-0.002, 0.002)), 0.014]) + quat_rotate(q_ndl, com_off)

            self._wrist_cam_jitters = configure_sim_arms(
                self.sim, NEEDLE_SUTURE_PORTS, self.arm_config, self.rng,
            )
            self._tactile_sensor.reset(self.rng)
            configure_sim_optics(self.sim, self.optics_config, self.rng)
            configure_sim_appearance(self.sim, self.appearance_config, self.rng)
            configure_sim_physiology(self.sim, self.physiology_config, self.rng)
            self._ecm_rig.reset(self.rng)

            self.sim.init_needle(p_ndl, q_ndl, radius = R_n, angle = ang_n, mass = 0.001, swage_to_suture = True)
            swage = self.sim.needle_arc_points(16)[-1]
            self.sim.init_suture(np.column_stack([
                np.linspace(swage[0], swage[0] + 0.095, 56),
                np.full(56, swage[1]),
                np.linspace(swage[2], swage[2] + 0.004, 56),
            ]))

            phi_g = 0.5 * ang_n - 0.7 * ang_n
            loc_g = np.array([R_n * np.cos(phi_g), R_n * np.sin(phi_g), 0.0]) - com_off
            q_r_init = quat_mul(quat_from_axis_angle([0, 1, 0], np.deg2rad(-68.0)), quat_from_axis_angle([1, 0, 0], -np.deg2rad(135.0)))
            p_r = p_ndl + quat_rotate(q_ndl, loc_g) - quat_rotate(q_r_init, np.array([0.0, 0.0, 0.012]))
            self._set_driver_immediate(1, p_r, q_r_init, 0.0)
            self.sim.attach_driver_needle(1, 0.7)
            self._set_driver_immediate(0, np.array([-0.024, -0.014, 0.032]), quat_from_axis_angle([1, 0, 0], -np.deg2rad(145.0)), 1.0)
            self._phase_command = 'drive curved needle through right wound lip'

    def _set_driver_immediate(self, arm: int, pos: np.ndarray, quat: np.ndarray, jaw: float):
        self._driver_pos[arm] = np.asarray(pos, dtype = np.float64).copy()
        self._driver_quat[arm] = quat_normalize(quat)
        self._driver_jaw[arm] = float(np.clip(jaw, 0.0, 1.0))
        self.sim.set_driver_instant(arm, self._driver_pos[arm], self._driver_quat[arm], self._driver_jaw[arm])

    def set_driver_world_target(self, arm: int, pos: np.ndarray, quat: np.ndarray, jaw: float):
        self._driver_pos[arm] = np.asarray(pos, dtype = np.float64).copy()
        self._driver_quat[arm] = quat_normalize(quat)
        self._driver_jaw[arm] = float(np.clip(jaw, 0.0, 1.0))

        if self.task == 'knot_tying' and arm == 1 and self._tail_pinned and self._driver_jaw[1] < 0.25:
            tip_r = self._driver_pos[1] + quat_rotate(self._driver_quat[1], np.array([0.0, 0.0, 0.012]))
            spts = self.sim.suture_positions()
            if len(spts) > self._tail_idx and np.linalg.norm(tip_r - spts[self._tail_idx]) < 0.0055:
                self.sim.set_suture_pinned(self._tail_idx, False)
                self._tail_pinned = False

        self.sim.set_driver(arm, self._driver_pos[arm], self._driver_quat[arm], self._driver_jaw[arm])

        if self.task == 'knot_tying' and arm == 1 and self._bite_pinned and not self._tail_pinned:
            if self.sim.telemetry()['right_grasp_type'] == 2:
                self.sim.set_suture_pinned(self._bite_idx, False)
                self._bite_pinned = False
                self._tail_grasped_once = True

    def camera_frame(self) -> tuple[np.ndarray, np.ndarray]:
        return self._ecm_rig.frame_tuple()

    def compute_relative_action(self, left_target, right_target) -> np.ndarray:
        return encode_bimanual_action(
            self._driver_pos, self._driver_quat, left_target, right_target, self.pos_step_scale,
            action_frame = self.action_frame,
            camera_rotmat = self._ecm_rig.frame_rotmat() if self.action_frame == 'camera' else None,
        )

    def _render_obs_views(self) -> dict[str, np.ndarray]:
        w, h = self.obs_image_size
        return render_obs_views(
            self.sim,
            default_multiview_cameras(self.sim, width = w, height = h, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig),
            self.camera_names,
            include_depth = self.include_depth, include_seg = self.include_seg,
            show_anchors = False, show_grid = True,
        )

    def _get_obs(self, d0: dict | None = None, d1: dict | None = None, tel: dict | None = None) -> dict[str, np.ndarray]:
        d0 = self.sim.driver_state(0) if d0 is None else d0
        d1 = self.sim.driver_state(1) if d1 is None else d1
        spts = self.sim.suture_positions()

        wraps = 0.0
        if len(spts) >= 4:
            back_r = d1.get('back', d1['pos'] + quat_rotate(d1['quat'], np.array([0.0, 0.0, -0.065])))
            wraps = shaft_wrap_count(spts, back_r, d1['tip'])
            if abs(wraps) > abs(self._peak_wraps):
                self._peak_wraps = wraps

        if self.obs_mode == 'pixels':
            joint = build_proprio_joint(
                d0, d1, self._driver_jaw[0], self._driver_jaw[1],
                use_measured = self.arm_config.uses_measured_proprio,
                camera_frame = self._ecm_rig.frame_tuple() if self.action_frame == 'camera' else None,
            )
            tactile = build_sensor_tactile(
                d0, d1, self.sim.jaw_state(0), self.sim.jaw_state(1),
                sensor_model = self._tactile_sensor,
            )
            obs = {'joint_state': joint, 'tactile': tactile}
            obs.update(self._render_obs_views())
            return obs

        tel = self.sim.telemetry() if tel is None else tel
        if len(spts) >= 8:
            keypoints = spts[np.linspace(1, len(spts) - 1, 8, dtype = int)].reshape(-1)
            tail_rel = spts[min(self._tail_idx, len(spts) - 1)] - d1['tip']
        else:
            keypoints, tail_rel = np.zeros(24), np.zeros(3)

        joint = np.concatenate([
            d0['pos'], quat_to_rot6d(d0['quat']), [self._driver_jaw[0], float(tel['left_grasp_type'] > 0)],
            d1['pos'], quat_to_rot6d(d1['quat']), [self._driver_jaw[1], float(tel['right_grasp_type'] > 0)],
            keypoints, tail_rel,
        ]).astype(np.float32)

        anc = self.sim.anchors()
        n_anc = float(np.sum(anc[:, 6] > 0.5)) if len(anc) > 0 else 0.0
        tactile = np.concatenate([
            d0['force'], d0['torque'], d1['force'], d1['torque'],
            [tel['tip_contact_force'], tel['max_tissue_stress'], tel['pinch_force'], self.sim.wound_gap(), wraps, n_anc],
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
        d0, d1 = self.sim.driver_state(0), self.sim.driver_state(1)
        tel = self.sim.telemetry()
        return self._get_obs(d0, d1, tel), {
            'phase': self._phase_command,
            'is_success': False,
            'arm_telemetry': build_arm_telemetry(d0, d1),
            'ecm_pose': self._ecm_rig.telemetry(),
            'physiology': self.sim.physiology_state(),
        }

    def step(self, action: np.ndarray):
        targets = decode_bimanual_action(
            action, self._driver_pos, self._driver_quat, self.pos_step_scale,
            [-0.12, -0.12, -0.01], [0.12, 0.12, 0.11],
            action_frame = self.action_frame,
            camera_rotmat = self._ecm_rig.frame_rotmat() if self.action_frame == 'camera' else None,
        )
        for arm, (new_p, new_q, jaw) in enumerate(targets):
            self.set_driver_world_target(arm, new_p, new_q, jaw)

        self.sim.step(1)
        d0, d1 = self.sim.driver_state(0), self.sim.driver_state(1)
        self._driver_pos, self._driver_quat = sync_commanded_poses(self._driver_pos, self._driver_quat, (d0, d1), self.arm_config)
        tel = self.sim.telemetry()
        self._ecm_rig.step(tel['time'], focus_point = 0.5 * (d0['tip'] + d1['tip']))
        if self.task == 'knot_tying' and self._bite_pinned and not self._tail_pinned and tel['right_grasp_type'] == 2:
            self.sim.set_suture_pinned(self._bite_idx, False)
            self._bite_pinned = False
            self._tail_grasped_once = True
        self._step_count += 1
        obs = self._get_obs(d0, d1, tel)

        reward = -0.005 * tel['tear_events'] - 0.001 * max(0.0, tel['max_tissue_stress'] - 1.5)
        is_success, knot_info = False, None

        if self.task == 'needle_drive':
            is_success = tel['puncture_events'] >= 2 and tel['exit_events'] >= 2 and tel['tear_events'] == 0
            reward += 10.0 * float(is_success)
        elif self.task == 'knot_tying':
            both_rel = tel['left_grasp_type'] == 0 and tel['right_grasp_type'] == 0 and self._tail_grasped_once
            self._steps_since_release = self._steps_since_release + 1 if both_rel else 0
            if (both_rel and self._steps_since_release >= 10 and self._steps_since_release % 4 == 2) or self._step_count >= self.max_steps:
                knot_info = classify_knot(self.sim.suture_positions())
                if both_rel and self._steps_since_release >= 10 and knot_info.knot_type == self.target_knot and knot_info.knot_radius < 0.0075:
                    is_success = True
                    reward += 10.0
        else:
            gap_closed = self._initial_wound_gap - self.sim.wound_gap()
            reward += 50.0 * max(0.0, gap_closed)
            if tel['exit_events'] >= 2 and gap_closed > 0.002:
                is_success = True
                reward += 10.0

        info: dict[str, Any] = {
            'is_success': is_success, 'telemetry': tel, 'arm_telemetry': build_arm_telemetry(d0, d1),
            'ecm_pose': self._ecm_rig.telemetry(), 'physiology': self.sim.physiology_state(),
            'wound_gap': self.sim.wound_gap(),
            'peak_wraps': float(self._peak_wraps), 'tail_grasped': bool(self._tail_grasped_once),
            'phase': self._phase_command,
        }
        if knot_info is not None:
            info['knot'] = knot_info
        return obs, float(reward), is_success, self._step_count >= self.max_steps, info

    def render(self) -> np.ndarray:
        cam = default_multiview_cameras(self.sim, width = self.render_size[0], height = self.render_size[1], ecm_rig = self._ecm_rig)['endo_left']
        return render_camera(self.sim, cam)

    def render_multiview(self) -> dict[str, np.ndarray]:
        cams = default_multiview_cameras(
            self.sim, width = self.render_size[0], height = self.render_size[1],
            wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
        keys = list(cams.keys())
        imgs = self.sim.render_cameras([cams[k] for k in keys])
        return {k: imgs[i] for i, k in enumerate(keys)}

    def render_quad(self, hud_lines: list[str] | None = None, *, rig: str = 'diagnostic') -> np.ndarray:
        return render_multiview_quad(
            self.sim, panel_w = self.render_size[0], panel_h = self.render_size[1],
            hud_lines = hud_lines, rig = rig, wrist_cam_jitters = self._wrist_cam_jitters, ecm_rig = self._ecm_rig,
        )
