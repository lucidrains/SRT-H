"""Comprehensive physics, kinematics, sensor, camera, and sim2real verification for shared dVRK arms.

Verifies every component of the 7-DoF dVRK PSM & EndoWrist arm upgrade across all 5 surgical envs:
  1. Exact 7-DoF analytical IK <-> FK round-trip precision & continuous multi-turn shaft roll
  2. Abdominal trocar Remote Center of Motion (RCM) collinearity across all 5 surgical environments
  3. EndoWrist distal clevis mechanical bend-angle clamping (no NaNs/flips)
  4. Prandtl-Ishlinskii cable play backlash & reversal hysteresis loop
  5. Two-way elastic mechanical compliance under tissue contact wrench (and elastic recovery)
  6. Discrete control command latency ring buffer
  7. Non-stationary motor-encoder FK drift, all 4 tactile sensor modes, and AsymmetricSRTEnv student/teacher split
  8. Rigid cannula-mounted wrist camera invariance under distal wrist articulation & extrinsic jitter
  9. Full closed-loop 12-phase surgical procedure completion under realistic 'dvrk' mode, determinism, & CPU speed
"""

from __future__ import annotations

import time

import numpy as np
import pytest

from SRT_H.envs import (
    ARM_CONFIG_PRESETS,
    DvrkArmConfig,
    TactileSensorModel,
    make_env,
)
from SRT_H.envs.appendectomy import AppendectomyEnv, collect_append_demo
from SRT_H.envs.cholecystectomy import CholecystectomyEnv, collect_chole_demo
from SRT_H.envs.cholecystectomy.render import srt_chole_cameras
from SRT_H.envs.common import (
    AsymmetricSRTEnv,
    quat_from_axis_angle,
    quat_from_z_dir,
    quat_mul,
    quat_normalize,
    quat_rotate,
    wrist_camera,
)
from SRT_H.envs.inguinal_hernia import InguinalHerniaEnv, collect_hernia_demo
from SRT_H.envs.suturing import SuturingEnv
from SRT_H.envs.ventral_hernia import VentralHerniaEnv, collect_ventral_demo


def test_1_analytical_ik_fk_roundtrip_and_multi_turn_roll():
    """Verify exact 7-DoF analytical IK <-> FK round-trip and continuous unwrapped roll past +/-180 deg."""
    cfg = DvrkArmConfig(
        rcm_enabled = True,
        wrist_max_bend_deg = 78.0,
        roll_limit_deg = 260.0,
        compliance_pos_mm_per_n = 0.0,
        compliance_rot_deg_per_nm = 0.0,
    )
    env = CholecystectomyEnv(randomize_scale = 0.0, arm_config = cfg)
    env.reset(seed = 0)
    sim = env.sim
    rng = np.random.default_rng(42)

    # 30 randomized reachable workspace poses (within trocar cone & 78 deg EndoWrist bend)
    for _ in range(30):
        for arm in (0, 1):
            st0 = sim.instrument_state(arm)
            rcm = st0['rcm_pos']
            p_tgt = st0['pos'] + rng.uniform(-0.015, 0.015, size = 3)
            shaft = (p_tgt - rcm)
            shaft = shaft / np.linalg.norm(shaft)
            # Construct orientation with random roll + bend <= 55 deg around shaft axis
            q_base = quat_from_z_dir(shaft)
            roll = float(rng.uniform(-np.pi, np.pi))
            bend_axis = np.array([np.cos(roll), np.sin(roll), 0.0])
            bend_ang = float(rng.uniform(0.0, np.deg2rad(55.0)))
            q_tgt = quat_normalize(quat_mul(q_base, quat_mul(
                quat_from_axis_angle([0.0, 0.0, 1.0], roll),
                quat_from_axis_angle(bend_axis, bend_ang),
            )))
            jaw_tgt = float(rng.uniform(0.0, 1.0))

            sim.set_instrument_instant(arm, p_tgt, q_tgt, jaw_tgt, 0)
            st = sim.instrument_state(arm)
            assert np.linalg.norm(st['pos'] - p_tgt) < 1e-6
            assert abs(float(np.dot(st['quat'], q_tgt))) > 1.0 - 1e-6
            assert abs(st['measured_jaw'] - jaw_tgt) < 1e-6

    # Continuous multi-turn unwrapped shaft roll past +180 deg up to +240 deg (inside +/-260 deg limit)
    env.reset(seed = 0)
    st = sim.instrument_state(1)
    p_fix = st['pos'].copy()
    shaft = (p_fix - st['rcm_pos'])
    shaft /= np.linalg.norm(shaft)
    q0 = quat_from_z_dir(shaft)
    sim.set_instrument_instant(1, p_fix, q0, 0.5, 0)

    rolls = []
    for deg in np.linspace(0.0, 240.0, 25):
        q_roll = quat_mul(q0, quat_from_axis_angle([0.0, 0.0, 1.0], np.deg2rad(deg)))
        sim.set_instrument_target(1, p_fix, q_roll, 0.5, 0)
        sim.step(1)
        st = sim.instrument_state(1)
        rolls.append(float(np.rad2deg(st['joints'][3])))
        assert abs(float(np.dot(st['quat'], q_roll))) > 0.9999

    # Roll must unwrap smoothly past +180 deg without jumping to -180 deg
    diffs = np.diff(rolls)
    assert np.all(diffs > 5.0) and np.all(diffs < 15.0), f'roll discontinuity detected: {rolls}'
    assert rolls[-1] > 230.0


def test_2_trocar_rcm_invariant_across_all_five_envs():
    """Verify abdominal trocar RCM collinearity and arm telemetry across all 5 surgical environments."""
    env_specs = [
        ('chole', lambda: CholecystectomyEnv(randomize_scale = 0.002, arm_config = 'nominal')),
        ('append', lambda: AppendectomyEnv(randomize_scale = 0.002, arm_config = 'nominal')),
        ('hernia', lambda: InguinalHerniaEnv(randomize_scale = 0.002, arm_config = 'nominal')),
        ('ventral', lambda: VentralHerniaEnv(randomize_scale = 0.002, arm_config = 'nominal')),
        ('suture_knot', lambda: SuturingEnv(task = 'knot_tying', randomize_scale = 0.002, arm_config = 'nominal')),
        ('suture_ndl', lambda: SuturingEnv(task = 'needle_drive', randomize_scale = 0.002, arm_config = 'nominal')),
    ]
    rng = np.random.default_rng(7)
    for name, ctor in env_specs:
        env = ctor()
        _, info0 = env.reset(seed = 0)
        assert 'arm_telemetry' in info0, f'{name} reset missing arm_telemetry'
        get_state = env.sim.driver_state if hasattr(env.sim, 'driver_state') else env.sim.instrument_state

        for _ in range(12):
            act = np.zeros(20, dtype = np.float32)
            act[0:3] = rng.uniform(-0.35, 0.35, size = 3)
            act[10:13] = rng.uniform(-0.35, 0.35, size = 3)
            act[3:9] = [1, 0, 0, 0, 1, 0]
            act[13:19] = [1, 0, 0, 0, 1, 0]
            act[9] = 1.0
            act[19] = 1.0
            _, _, _, _, info = env.step(act)
            assert 'arm_telemetry' in info
            assert all(np.isfinite(v) for v in info['arm_telemetry'].values())

            for arm in (0, 1):
                st = get_state(arm)
                rcm = st['rcm_pos']
                v_clevis = st['pos'] - rcm
                v_back = st['back'] - rcm
                # Exact trocar RCM collinearity: clevis, shaft back, and RCM are collinear
                col_err = float(np.linalg.norm(np.cross(v_clevis, v_back)))
                assert col_err < 1e-8, f'{name} arm {arm} RCM violation: {col_err}'
                # shaft_dir must point directly from RCM through clevis
                s_exp = v_clevis / np.linalg.norm(v_clevis)
                assert np.linalg.norm(st['shaft_dir'] - s_exp) < 1e-6
                assert env.arm_config.min_insert_m - 1e-3 <= st['insertion_m'] <= env.arm_config.max_insert_m + 1e-3


def test_3_endowrist_bend_limit_clamping():
    """Verify distal EndoWrist mechanically clamps impossible bends cleanly without NaNs or flips."""
    cfg = DvrkArmConfig(
        rcm_enabled = True,
        wrist_max_bend_deg = 70.0,
        compliance_pos_mm_per_n = 0.0,
        compliance_rot_deg_per_nm = 0.0,
    )
    env = CholecystectomyEnv(randomize_scale = 0.0, arm_config = cfg)
    env.reset(seed = 0)
    st0 = env.sim.instrument_state(1)
    p = st0['pos'].copy()
    shaft = st0['shaft_dir']
    q_straight = quat_from_z_dir(shaft)
    # Command 135 deg impossible foldback relative to cannula shaft
    q_impossible = quat_mul(q_straight, quat_from_axis_angle([1.0, 0.0, 0.0], np.deg2rad(135.0)))
    env.sim.set_instrument_target(1, p, q_impossible, 0.5, 0)
    env.sim.step(1)

    st = env.sim.instrument_state(1)
    assert np.all(np.isfinite(st['pos'])) and np.all(np.isfinite(st['quat']))
    assert st['wrist_bend_deg'] <= 70.05
    assert st['wrist_bend_deg'] >= 69.0
    assert np.linalg.norm(st['pos'] - p) < 1e-5


def test_4_prandtl_ishlinskii_cable_backlash_hysteresis():
    """Verify rate-independent cable play operator produces reversal deadband and motor-vs-distal gap."""
    cfg = DvrkArmConfig(
        rcm_enabled = True,
        rcm_backlash_deg = 0.6,
        insert_backlash_mm = 1.6,
        roll_backlash_deg = 2.0,
        wrist_backlash_deg = 2.5,
        jaw_backlash = 0.08,
        servo_tau_s = 0.0,
        latency_steps = 0,
        compliance_pos_mm_per_n = 0.0,
        compliance_rot_deg_per_nm = 0.0,
    )
    env = CholecystectomyEnv(randomize_scale = 0.0, arm_config = cfg)
    env.reset(seed = 0)
    sim = env.sim
    st0 = sim.instrument_state(1)
    p0 = st0['pos'].copy()
    q0 = st0['quat'].copy()
    s_dir = st0['shaft_dir'].copy()

    # Drive forward +8 mm along insertion axis to load the forward backlash edge
    for k in range(1, 9):
        sim.set_instrument_target(1, p0 + s_dir * (0.001 * k), q0, 1.0 - 0.1 * k, 0)
        sim.step(1)
    st_fwd = sim.instrument_state(1)
    # Distal insertion must lag behind motor encoder by ~insert_backlash_mm (1.6 mm)
    assert st_fwd['backlash_err_mm'] > 1.2
    assert np.linalg.norm(st_fwd['measured_pos'] - st_fwd['pos']) * 1000.0 > 1.2

    # Reverse by 1.2 mm (< 2 * half_band = 3.2 mm): physical tip stays inside deadband while motor reverses!
    p_fwd_true = st_fwd['pos'].copy()
    p_fwd_meas = st_fwd['measured_pos'].copy()
    sim.set_instrument_target(1, p0 + s_dir * 0.0068, q0, 0.28, 0)
    sim.step(1)
    st_rev = sim.instrument_state(1)
    motor_shift_mm = float(np.linalg.norm(st_rev['measured_pos'] - p_fwd_meas) * 1000.0)
    true_shift_mm = float(np.linalg.norm(st_rev['pos'] - p_fwd_true) * 1000.0)
    assert motor_shift_mm > 1.0, f'expected motor to reverse >1 mm, got {motor_shift_mm:.3f}'
    assert true_shift_mm < 0.05, f'expected distal tip inside backlash deadband, moved {true_shift_mm:.3f} mm'


def test_5_two_way_elastic_mechanical_compliance():
    """Verify contact wrench elastically deflects true distal pose away from motor encoder and springs back."""
    cfg = DvrkArmConfig(
        rcm_enabled = True,
        compliance_pos_mm_per_n = 1.5,
        compliance_rot_deg_per_nm = 10.0,
        compliance_max_pos_mm = 6.0,
        compliance_max_rot_deg = 12.0,
    )
    env = CholecystectomyEnv(randomize_scale = 0.0, arm_config = cfg)
    env.reset(seed = 0)
    sim = env.sim

    # Push right dissector steadily into the liver parenchyma (+y toward liver surface)
    st = sim.instrument_state(1)
    p_start = st['pos'].copy()
    q_fix = st['quat'].copy()
    peak_defl = 0.0
    peak_force = 0.0
    aligned_count = 0

    for k in range(1, 35):
        p_tgt = p_start + np.array([0.006, 0.0014 * k, 0.005])
        sim.set_instrument_target(1, p_tgt, q_fix, 0.0, 0)
        sim.step(1)
        st = sim.instrument_state(1)
        fn = float(np.linalg.norm(st['force']))
        peak_force = max(peak_force, fn)
        peak_defl = max(peak_defl, st['compliance_defl_mm'])
        if fn > 0.25 and st['compliance_defl_mm'] > 0.2:
            # Elastic deflection must oppose penetration (aligned with reaction force on tool)
            if float(np.dot(st['compliance_disp'], st['force'])) > 0.0:
                aligned_count += 1
            # Encoder-side measured_pos stays at motor FK while true_pos deflects
            assert np.linalg.norm(st['pos'] - st['measured_pos']) * 1000.0 > 0.2

    assert peak_force > 0.5, f'expected substantial tissue contact force, got {peak_force:.3f} N'
    assert peak_defl > 0.5, f'expected elastic compliance deflection >0.5 mm, got {peak_defl:.3f} mm'
    assert aligned_count >= 3

    # Retract clear of tissue: elastic compliance must relax smoothly back toward zero
    for _ in range(25):
        sim.set_instrument_target(1, p_start, q_fix, 1.0, 0)
        sim.step(1)
    st_free = sim.instrument_state(1)
    assert st_free['compliance_defl_mm'] < 0.15


def test_6_command_latency_ring_buffer():
    """Verify latency_steps delays physical motion onset by exactly N control frames."""
    cfg = DvrkArmConfig(
        rcm_enabled = True,
        latency_steps = 3,
        servo_tau_s = 0.0,
        compliance_pos_mm_per_n = 0.0,
        compliance_rot_deg_per_nm = 0.0,
    )
    env = CholecystectomyEnv(randomize_scale = 0.0, arm_config = cfg)
    env.reset(seed = 0)
    sim = env.sim
    st0 = sim.instrument_state(1)
    p0, q0 = st0['pos'].copy(), st0['quat'].copy()
    p_jump = p0 + np.array([0.004, 0.0, 0.0])

    # Issue jump command and step 4 times: frames 0, 1, 2 stay put; frame 3 executes the jump!
    disps = []
    for _ in range(4):
        sim.set_instrument_target(1, p_jump, q0, 0.0, 0)
        sim.step(1)
        st = sim.instrument_state(1)
        disps.append(float(np.linalg.norm(st['pos'] - p0) * 1000.0))

    assert disps[0] < 0.05 and disps[1] < 0.05 and disps[2] < 0.05, f'premature motion under 3-frame latency: {disps}'
    assert disps[3] > 3.5, f'expected delayed jump on frame 3, got {disps}'


def test_7_encoder_fk_drift_tactile_modes_and_asymmetric_split():
    """Verify pixel obs exposes encoder FK error + realistic tactile modes while state teacher stays privileged."""
    # 1. All 4 tactile sensor modes directly
    raw = np.zeros(18, dtype = np.float32)
    raw[0:3] = [0.08, 0.05, 0.04]   # small force (< 0.18 N cable friction deadband)
    raw[6:9] = [0.10, 0.10, 0.85]   # pinch, clamp, strong distal jaw shear
    raw[9:12] = [1.50, -0.40, 0.30] # large force (> 0.18 N)
    raw[15:18] = [1.20, 1.10, 0.90]

    for mode in ('ideal', 'noisy_ft', 'motor_current', 'none'):
        m = TactileSensorModel(DvrkArmConfig(tactile_mode = mode))
        m.reset(np.random.default_rng(123))
        reading = m.read(raw)
        assert reading.shape == (18,) and np.all(np.isfinite(reading))
        if mode == 'ideal':
            np.testing.assert_allclose(reading, raw, atol = 1e-6)
        elif mode == 'none':
            assert np.all(reading == 0.0)
        elif mode == 'motor_current':
            # Distal jaw shear is unobservable from proximal motor currents
            assert reading[8] == 0.0 and reading[17] == 0.0
        elif mode == 'noisy_ft':
            assert not np.allclose(reading, raw)
            assert reading[15] > 0.2 and reading[17] > 0.1

    # 2. Pixel env in 'dvrk' mode exposes biased encoder FK & motor_current tactile
    env_px = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (64, 64), randomize_scale = 0.0, arm_config = 'dvrk')
    obs, _ = env_px.reset(seed = 5)
    d0, d1 = env_px.sim.instrument_state(0), env_px.sim.instrument_state(1)
    # Left proprio position sits in obs['joint_state'][0:3], right in [10:13]
    assert np.linalg.norm(obs['joint_state'][0:3] - d0['measured_pos']) < 1e-5
    assert np.linalg.norm(obs['joint_state'][10:13] - d1['measured_pos']) < 1e-5
    fk_err_mm = max(
        float(np.linalg.norm(obs['joint_state'][0:3] - d0['pos']) * 1000.0),
        float(np.linalg.norm(obs['joint_state'][10:13] - d1['pos']) * 1000.0),
    )
    assert fk_err_mm > 0.8, f'expected realistic >0.8 mm encoder FK error in dvrk mode, got {fk_err_mm:.2f} mm'
    assert obs['tactile'][8] == 0.0 and obs['tactile'][17] == 0.0

    # 3. 'dvrk_hard' zeroes tactile (tactile_mode='none')
    env_hard = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (64, 64), randomize_scale = 0.0, arm_config = 'dvrk_hard')
    obs_h, _ = env_hard.reset(seed = 5)
    assert np.all(obs_h['tactile'] == 0.0)

    # 4. AsymmetricSRTEnv keeps ground truth for state teacher while giving realistic measured FK/tactile to pixel student
    base = CholecystectomyEnv(obs_mode = 'state_pixels', obs_image_size = (64, 64), randomize_scale = 0.0, arm_config = 'dvrk')
    asym = AsymmetricSRTEnv(base, train_seeds = [5])
    obs_a, _ = asym.reset()
    d0 = base.sim.instrument_state(0)
    assert np.linalg.norm(obs_a['teacher_joint'][0, 0:3] - d0['pos']) < 1e-5
    assert np.linalg.norm(obs_a['joint_state'][0, 0:3] - d0['measured_pos']) < 1e-5
    assert obs_a['tactile'][0, 8] == 0.0 and obs_a['tactile'][0, 17] == 0.0


def test_8_cannula_mounted_wrist_camera_invariance_and_visual_articulation():
    """Verify wrist_camera stays rigid on trocar cannula while articulating EndoWrist jaws visibly swing in pixels."""
    env = CholecystectomyEnv(randomize_scale = 0.0, arm_config = 'nominal')
    env.reset(seed = 0)
    sim = env.sim
    st0 = sim.instrument_state(1)
    p_fix = st0['pos'].copy()
    q_straight = quat_from_z_dir(st0['shaft_dir'])

    sim.set_instrument_instant(1, p_fix, q_straight, 0.9, 0)
    st_a = sim.instrument_state(1)
    cam_a = wrist_camera(st_a, width = 96, height = 96, name = 'wrist_right')
    img_a = sim.render_camera(cam_a)

    # Bend distal EndoWrist 50 deg while keeping clevis position fixed (cannula does NOT move!)
    q_bent = quat_mul(q_straight, quat_from_axis_angle([0.0, 1.0, 0.0], np.deg2rad(50.0)))
    sim.set_instrument_instant(1, p_fix, q_bent, 0.9, 0)
    st_b = sim.instrument_state(1)
    cam_b = wrist_camera(st_b, width = 96, height = 96, name = 'wrist_right')
    img_b = sim.render_camera(cam_b)

    # Camera pose in world frame must be invariant to distal wrist articulation
    assert np.linalg.norm(cam_a.eye - cam_b.eye) < 1e-8
    assert np.linalg.norm(cam_a.target - cam_b.target) < 1e-8
    assert np.linalg.norm(cam_a.up - cam_b.up) < 1e-8
    # Yet the articulated jaws visibly sweep across the camera image!
    diff = float(np.mean(np.abs(img_a.astype(np.float32) - img_b.astype(np.float32))))
    assert diff > 2.0, f'expected articulated jaws to visibly swing in cannula wrist cam, got diff={diff:.3f}'

    # Per-episode extrinsic calibration jitter in 'dvrk' mode perturbs wrist_camera deterministically
    env_j = CholecystectomyEnv(randomize_scale = 0.0, arm_config = 'dvrk')
    env_j.reset(seed = 11)
    cams_no_jit = srt_chole_cameras(env_j.sim, width = 64, height = 64)
    cams_jit = srt_chole_cameras(env_j.sim, width = 64, height = 64, wrist_cam_jitters = env_j._wrist_cam_jitters)
    assert np.linalg.norm(cams_jit['wrist_right'].eye - cams_no_jit['wrist_right'].eye) > 1e-4


def test_9_full_dvrk_closed_loop_procedures_determinism_and_speed():
    """Verify full 12-phase surgical experts succeed under realistic 'dvrk' mode, bit-exact determinism, and >150 FPS."""
    for name, cls, fn, max_steps in [
        ('chole', CholecystectomyEnv, collect_chole_demo, 480),
        ('append', AppendectomyEnv, collect_append_demo, 520),
        ('hernia', InguinalHerniaEnv, collect_hernia_demo, 540),
        ('ventral', VentralHerniaEnv, collect_ventral_demo, 520),
    ]:
        env = cls(randomize_scale = 0.0020, max_steps = max_steps, arm_config = 'dvrk')
        demo = fn(env, seed = 0, randomize_scale = 0.0020)
        assert demo.is_success, f'{name} failed under realistic dvrk arm_config: {demo.metrics}'
        d0, d1 = env.sim.instrument_state(0), env.sim.instrument_state(1)
        assert max(d0['backlash_err_mm'], d1['backlash_err_mm']) > 0.2
        fk_err = max(
            float(np.linalg.norm(d0['measured_pos'] - d0['pos']) * 1000.0),
            float(np.linalg.norm(d1['measured_pos'] - d1['pos']) * 1000.0),
        )
        assert fk_err > 0.5

    # Bit-exact determinism in 'dvrk' mode (including PRNG FK drift/noise, tactile drift, and pixel views)
    def run_trace():
        e = make_env('cholecystectomy', obs_mode = 'pixels', obs_image_size = (64, 64), arm_config = 'dvrk')
        obs0, _ = e.reset(seed = 19)
        rng = np.random.default_rng(77)
        outs = [obs0]
        for _ in range(10):
            act = np.zeros(20, dtype = np.float32)
            act[0:3] = rng.uniform(-0.4, 0.4, size = 3)
            act[10:13] = rng.uniform(-0.4, 0.4, size = 3)
            act[3:9] = [1, 0, 0, 0, 1, 0]
            act[13:19] = [1, 0, 0, 0, 1, 0]
            act[9] = rng.uniform(-1, 1)
            act[19] = rng.uniform(-1, 1)
            obs, _, _, _, _ = e.step(act)
            outs.append(obs)
        return outs

    t1, t2 = run_trace(), run_trace()
    for o1, o2 in zip(t1, t2):
        np.testing.assert_array_equal(o1['joint_state'], o2['joint_state'])
        np.testing.assert_array_equal(o1['tactile'], o2['tactile'])
        np.testing.assert_array_equal(o1['images'], o2['images'])

    # CPU speed check under full 'dvrk' arm physics (>150 FPS)
    env_spd = CholecystectomyEnv(obs_mode = 'state', arm_config = 'dvrk')
    env_spd.reset(seed = 0)
    act = np.zeros(20, dtype = np.float32)
    act[3:9] = [1, 0, 0, 0, 1, 0]
    act[13:19] = [1, 0, 0, 0, 1, 0]
    act[0] = 0.25
    act[10] = -0.25
    for _ in range(10):
        env_spd.step(act)
    t0 = time.perf_counter()
    n_steps = 120
    for _ in range(n_steps):
        env_spd.step(act)
    fps = n_steps / (time.perf_counter() - t0)
    assert fps > 150.0, f'expected >150 FPS under full dvrk arm physics, got {fps:.1f} FPS'
