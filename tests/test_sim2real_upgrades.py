"""Tests for the 3 clinical sim2real simulator upgrades:
  1. Clinical tissue/instrument appearance DR + opaque dissectible Calot/mesoappendix fat sheath & Lund's node
  2. Living physiology: diaphragmatic respiratory motion + intact-artery-only systolic pulsation
  3. Dynamic 4-DoF stereo ECM rig + camera/EE-frame relative actions + dVRK anti-windup oracle-leak fix
"""

from __future__ import annotations

import numpy as np

from SRT_H.envs import (
    AppendectomyEnv,
    CholecystectomyEnv,
    InguinalHerniaEnv,
    SuturingEnv,
    VentralHerniaEnv,
    collect_append_demo,
    collect_chole_demo,
    make_env,
    resolve_arm_config,
)
from SRT_H.envs.common import (
    SEG_FIBER,
    SEG_VESSEL_1,
    SEG_VESSEL_2,
    decode_bimanual_action,
    encode_bimanual_action,
    quat_from_axis_angle,
    quat_mul,
    quat_normalize,
    sync_commanded_poses,
)


def test_1_clinical_appearance_dr_and_opaque_dissectible_fat_veil():
    """Clinical mode removes cartoon hues/neon sleeves, varies deterministically under DR, and
    occludes Calot's triangle & mesoappendix vessels behind opaque fat until bluntly dissected."""
    # Textbook vs Clinical vs Randomized visual shift & deterministic per-seed DR
    e_tb = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (96, 96), include_seg = True, appearance_config = 'textbook')
    e_cl = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (96, 96), include_seg = True, appearance_config = 'clinical')
    e_dr1 = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (96, 96), include_seg = True, appearance_config = 'randomized')
    e_dr2 = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (96, 96), include_seg = True, appearance_config = 'randomized')

    o_tb, _ = e_tb.reset(seed = 5)
    o_cl, _ = e_cl.reset(seed = 5)
    o_dr1, _ = e_dr1.reset(seed = 5)
    o_dr1_dup, _ = e_dr2.reset(seed = 5)
    o_dr2_diff, _ = e_dr2.reset(seed = 17)

    np.testing.assert_array_equal(o_dr1['images'], o_dr1_dup['images'])
    assert float(np.abs(o_tb['images'][0].astype(np.float32) - o_cl['images'][0].astype(np.float32)).mean()) > 6.0
    assert float(np.abs(o_dr1['images'][0].astype(np.float32) - o_dr2_diff['images'][0].astype(np.float32)).mean()) > 4.0

    # Opaque Calot fat sheath physically occludes cystic duct & artery behind SegFiber at t=0
    seg_tb = o_tb['segmentation'][0]
    seg_cl = o_cl['segmentation'][0]
    vis_tb = int(np.sum((seg_tb == SEG_VESSEL_1) | (seg_tb == SEG_VESSEL_2)))
    vis_cl_before = int(np.sum((seg_cl == SEG_VESSEL_1) | (seg_cl == SEG_VESSEL_2)))
    fat_cl_before = int(np.sum(seg_cl == SEG_FIBER))
    assert vis_tb > 20 and vis_cl_before < vis_tb * 0.70, (
        f'expected opaque fat sheath to occlude Calot vessels at t=0: tb={vis_tb}, cl={vis_cl_before}'
    )
    assert fat_cl_before > int(np.sum(seg_tb == SEG_FIBER)), 'clinical fat veil should expand SegFiber coverage'

    # Run expert dissection on clinical chole env and verify vessels emerge once Calot fat sheath is cleared!
    e_dis = CholecystectomyEnv(
        obs_mode = 'state', appearance_config = 'clinical', randomize_scale = 0.0,
    )
    e_dis.reset(seed = 0)
    cam0 = e_dis._all_cameras(96, 96)['endo_left']
    seg_before = e_dis.sim.render_camera(cam0, include_seg = True)['seg']
    vis0 = int(np.sum((seg_before == SEG_VESSEL_1) | (seg_before == SEG_VESSEL_2)))

    demo = collect_chole_demo(e_dis, seed = 0, randomize_scale = 0.0)
    assert demo.is_success
    # Replay only through phase 1 (Calot blunt dissection) so vessels are intact & newly exposed!
    e_dis.reset(seed = 0)
    for act, rtool in zip(demo.actions, demo.right_tools):
        _, _, _, _, info = e_dis.step(act, right_tool = int(rtool))
        if info['telemetry']['calot_fibers_intact'] == 0:
            break
    assert info['telemetry']['calot_fibers_intact'] == 0
    seg_after = e_dis.sim.render_camera(cam0, include_seg = True)['seg']
    vis_after = int(np.sum((seg_after == SEG_VESSEL_1) | (seg_after == SEG_VESSEL_2)))
    assert vis_after > vis0 * 1.4, (
        f'dissecting Calot fat sheath must reveal buried vessels: before={vis0}, after={vis_after}'
    )

    # All 5 procedures render cleanly in clinical & randomized modes without NaNs or artifacts
    for cls, kw in [
        (AppendectomyEnv, {}),
        (InguinalHerniaEnv, {}),
        (VentralHerniaEnv, {}),
        (SuturingEnv, {'task': 'knot_tying'}),
    ]:
        e = cls(obs_mode = 'pixels', obs_image_size = (64, 64), appearance_config = 'randomized', **kw)
        o, _ = e.reset(seed = 3)
        assert o['images'].shape == (4, 64, 64, 3) and o['images'].dtype == np.uint8


def test_2_living_respiratory_motion_and_artery_only_pulsation():
    """Respiration smoothly displaces organs at ventilator frequency; systolic pulsation moves
    ONLY perfused arteries (zero pulsation on cystic duct / CBD / vas deferens / nerves)."""
    env = CholecystectomyEnv(
        obs_mode = 'state', randomize_scale = 0.0,
        physiology_config = 'living',
    )
    _, info0 = env.reset(seed = 4)
    assert info0['physiology']['enabled']

    zero_act = np.zeros(20, dtype = np.float32)
    zero_act[3:9] = [1, 0, 0, 0, 1, 0]
    zero_act[13:19] = [1, 0, 0, 0, 1, 0]

    resp_z = []
    gb_z = []
    for _ in range(180):  # 3.0 s (> half a respiratory cycle)
        _, _, _, _, info = env.step(zero_act)
        resp_z.append(float(info['physiology']['resp_disp_m'][2]))
        gb_com, _ = env.sim.gb_com_and_neck()
        gb_z.append(float(gb_com[2]))

    resp_p2p_mm = (max(resp_z) - min(resp_z)) * 1000.0
    gb_p2p_mm = (max(gb_z) - min(gb_z)) * 1000.0
    assert resp_p2p_mm > 3.5, f'expected physiological respiratory excursion >3.5 mm, got {resp_p2p_mm:.2f} mm'
    assert gb_p2p_mm > 2.5, f'expected gallbladder to breathe organically >2.5 mm, got {gb_p2p_mm:.2f} mm'

    # Isolate arterial pulsation with zero respiratory motion: cystic artery pulses, cystic duct does NOT!
    from SRT_H.envs.common import PhysiologyConfig
    pulse_only = PhysiologyConfig(
        enabled = True, resp_freq_hz = 0.0, resp_amp_mm = (0.0, 0.0, 0.0),
        randomize_phase = False, heart_rate_hz = 1.25, pulse_rad_frac = 0.20, pulse_lat_amp_mm = 0.40,
    )
    e_p = CholecystectomyEnv(obs_mode = 'state', randomize_scale = 0.0, physiology_config = pulse_only)
    e_p.reset(seed = 0)
    for _ in range(25):  # let gravity settle
        e_p.step(zero_act)
    duct_hist, art_hist = [], []
    for _ in range(70):  # > 1 full cardiac cycle at 1.25 Hz
        e_p.step(zero_act)
        duct_hist.append(e_p.sim.vessel_state(1)['pos'][7].copy())
        art_hist.append(e_p.sim.vessel_state(2)['pos'][7].copy())
    duct_arr = np.asarray(duct_hist)
    art_arr = np.asarray(art_hist)
    duct_amp_mm = float(np.linalg.norm(duct_arr.max(axis = 0) - duct_arr.min(axis = 0)) * 1000.0)
    art_amp_mm = float(np.linalg.norm(art_arr.max(axis = 0) - art_arr.min(axis = 0)) * 1000.0)
    assert art_amp_mm > 0.18, f'expected intact cystic artery systolic pulsation >0.18 mm, got {art_amp_mm:.3f} mm'
    assert art_amp_mm > duct_amp_mm * 2.5, (
        f'artery must pulsate distinctly more than cystic duct: artery={art_amp_mm:.3f} mm, duct={duct_amp_mm:.3f} mm'
    )


def test_3_dynamic_ecm_rig_and_camera_ee_action_frame_invariance():
    """Dynamic 4-DoF stereo ECM varies pose/roll/zoom per seed & drifts smoothly; camera/EE-frame
    actions are exact encode/decode inverses and invariant to arbitrary 3D camera roll."""
    # Exact mathematical encode/decode round-trip invariance across all 3 action frames
    curr_p = [np.array([0.012, -0.010, 0.025]), np.array([-0.014, -0.008, 0.020])]
    curr_q = [
        quat_from_axis_angle([0.3, 0.8, -0.5], 0.9),
        quat_from_axis_angle([-0.6, 0.4, 0.7], 1.2),
    ]
    tgt_l = (curr_p[0] + np.array([0.0018, -0.0014, 0.0021]), quat_mul(quat_from_axis_angle([0.2, -0.7, 0.6], 0.15), curr_q[0]), 0.35)
    tgt_r = (curr_p[1] + np.array([-0.0022, 0.0011, -0.0015]), quat_mul(quat_from_axis_angle([0.8, 0.1, -0.4], 0.22), curr_q[1]), 0.82)

    # Arbitrary rolled 30-deg laparoscope rotation matrix
    from SRT_H.envs.common.math3d import quat_to_rotmat
    R_cam = quat_to_rotmat(quat_from_axis_angle([0.4, -0.8, 0.45], np.deg2rad(37.0)))

    for frame in ('world', 'camera', 'ee'):
        act = encode_bimanual_action(
            curr_p, curr_q, tgt_l, tgt_r, 0.004,
            action_frame = frame, camera_rotmat = R_cam if frame == 'camera' else None,
        )
        dec = decode_bimanual_action(
            act, curr_p, curr_q, 0.004, [-0.1, -0.1, -0.1], [0.1, 0.1, 0.1],
            action_frame = frame, camera_rotmat = R_cam if frame == 'camera' else None,
        )
        for (tp, tq, tj), (dp, dq, dj) in zip((tgt_l, tgt_r), dec):
            np.testing.assert_allclose(dp, tp, atol = 1e-6)
            assert abs(float(np.dot(quat_normalize(tq), quat_normalize(dq)))) > 0.999999
            assert abs(dj - tj) < 1e-6

    # Dynamic ECM varies deterministically across seeds and drifts smoothly over time
    e1 = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (64, 64), ecm_config = 'dvrk', action_frame = 'camera')
    e2 = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (64, 64), ecm_config = 'dvrk', action_frame = 'camera')
    o1a, i1a = e1.reset(seed = 11)
    o1b, i1b = e2.reset(seed = 11)
    _, i2 = e2.reset(seed = 29)
    np.testing.assert_array_equal(o1a['images'], o1b['images'])
    np.testing.assert_allclose(i1a['ecm_pose']['eye'], i1b['ecm_pose']['eye'])
    assert abs(i1a['ecm_pose']['roll_deg'] - i2['ecm_pose']['roll_deg']) > 1.0
    assert float(np.linalg.norm(i1a['ecm_pose']['eye'] - i2['ecm_pose']['eye'])) > 0.002

    # Drift moves ECM eye smoothly during stepping
    eye0 = i1a['ecm_pose']['eye'].copy()
    zero_act = np.zeros(20, dtype = np.float32)
    zero_act[3:9] = [1, 0, 0, 0, 1, 0]
    zero_act[13:19] = [1, 0, 0, 0, 1, 0]
    for _ in range(45):
        _, _, _, _, info_step = e1.step(zero_act)
    drift_mm = float(np.linalg.norm(info_step['ecm_pose']['eye'] - eye0) * 1000.0)
    assert drift_mm > 0.3, f'expected smooth intraoperative ECM drift >0.3 mm, got {drift_mm:.3f} mm'


def test_4_anti_windup_oracle_leak_eliminated():
    """sync_commanded_poses must anchor strictly on motor-side encoder_pos and be 100% invariant
    to unobservable distal cable backlash / elastic tissue compliance shifts in true pos."""
    cfg = resolve_arm_config('dvrk')
    cmd_p = [np.array([0.050, 0.0, 0.0]), np.array([-0.050, 0.0, 0.0])]
    cmd_q = [np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 0.0, 1.0])]
    enc_0 = np.array([0.000, 0.0, 0.0])
    enc_1 = np.array([0.000, 0.0, 0.0])

    # Two identical encoder states, but huge distal compliance + backlash deflection on true `pos`!
    st_undeflected = [
        {'pos': enc_0.copy(), 'quat': cmd_q[0], 'encoder_pos': enc_0.copy(), 'measured_pos': enc_0 + 0.003},
        {'pos': enc_1.copy(), 'quat': cmd_q[1], 'encoder_pos': enc_1.copy(), 'measured_pos': enc_1 - 0.003},
    ]
    st_deflected = [
        {'pos': enc_0 + np.array([0.008, -0.006, 0.005]), 'quat': cmd_q[0], 'encoder_pos': enc_0.copy(), 'measured_pos': enc_0 + 0.003},
        {'pos': enc_1 + np.array([-0.007, 0.005, -0.004]), 'quat': cmd_q[1], 'encoder_pos': enc_1.copy(), 'measured_pos': enc_1 - 0.003},
    ]
    p_a, _ = sync_commanded_poses(cmd_p, cmd_q, st_undeflected, cfg)
    p_b, _ = sync_commanded_poses(cmd_p, cmd_q, st_deflected, cfg)
    np.testing.assert_array_equal(p_a[0], p_b[0])
    np.testing.assert_array_equal(p_a[1], p_b[1])
    # And confirm it clamped to cmd_lead_max_m from encoder_pos (not true pos)
    np.testing.assert_allclose(np.linalg.norm(p_a[0] - enc_0), cfg.cmd_lead_max_m, atol = 1e-9)


def test_5_full_closed_loop_sim2real_stack_and_determinism():
    """Full 12-phase cholecystectomy & appendectomy succeed end-to-end with ALL 3 upgrades active
    simultaneously: clinical/randomized appearance + living physiology + dynamic rolled ECM +
    camera-frame relative actions + full dvrk arms + optics, with bit-exact determinism."""
    for name, cls, fn, max_steps in [
        ('chole', CholecystectomyEnv, collect_chole_demo, 500),
        ('append', AppendectomyEnv, collect_append_demo, 540),
    ]:
        env = cls(
            randomize_scale = 0.0018,
            max_steps = max_steps,
            arm_config = 'dvrk',
            appearance_config = 'randomized',
            physiology_config = 'gentle',
            ecm_config = 'dvrk',
            action_frame = 'camera',
        )
        demo = fn(env, seed = 0, randomize_scale = 0.0018)
        assert demo.is_success, f'{name} failed under full sim2real stack: {demo.metrics}'

    # Bit-exact determinism in full pixel sim2real mode
    def trace():
        e = make_env(
            'cholecystectomy', obs_mode = 'pixels', obs_image_size = (64, 64),
            arm_config = 'dvrk', appearance_config = 'randomized',
            physiology_config = 'living', ecm_config = 'dvrk', action_frame = 'camera',
        )
        o0, _ = e.reset(seed = 42)
        rng = np.random.default_rng(9)
        seq = [o0]
        for _ in range(6):
            a = np.zeros(20, dtype = np.float32)
            a[0:3] = rng.uniform(-0.3, 0.3, size = 3)
            a[10:13] = rng.uniform(-0.3, 0.3, size = 3)
            a[3:9] = [1, 0, 0, 0, 1, 0]
            a[13:19] = [1, 0, 0, 0, 1, 0]
            o, _, _, _, _ = e.step(a)
            seq.append(o)
        return seq

    s1, s2 = trace(), trace()
    for a, b in zip(s1, s2):
        np.testing.assert_array_equal(a['images'], b['images'])
        np.testing.assert_array_equal(a['joint_state'], b['joint_state'])
        np.testing.assert_array_equal(a['tactile'], b['tactile'])
