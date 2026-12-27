"""Physics verification & closed-loop hierarchical SRT tests for CholecystectomyEnv (main SRT-H env).

Verifies:
  1. Deformable Neo-Hookean FEM anatomy (liver bed + pear gallbladder) & gentle retraction
  2. Complete 8-phase closed-loop laparoscopic gallbladder removal strictly via `env.step(action)`:
     Calot's fascia dissection -> 3 clips cystic duct -> cut duct -> 3 clips cystic artery ->
     cut artery -> liver-bed dissection -> gallbladder extraction (0 blood loss, 0 bile leak, 0 CBD injury)
  3. Safety physics: cutting unclipped cystic artery triggers active pulsatile arterial hemorrhage;
     cutting unclipped cystic duct triggers active bile leakage; clipping/cutting CBD sets `cbd_injured`
  4. Bit-exact determinism, throughput (>150 FPS on M1 Pro), & end-to-end hierarchical `SRT`
     training + closed-loop `act()` with HLP-driven surgical tool exchanges!
"""

import time

import numpy as np
import torch

from SRT_H.envs import (
    CHOLE_CORRECTIVE_COMMANDS,
    CHOLE_PHASES,
    CholecystectomyEnv,
    TOOL_CLIP_APPLIER,
    TOOL_DISSECTOR,
    TOOL_HOOK_CAUTERY,
    TOOL_SCISSORS,
    collect_chole_demo,
    make_env,
    render_chole_quad,
    run_unsafe_cut_demo,
)
from SRT_H.envs.cholecystectomy.eval_srt import run_chole_rollout
from SRT_H.envs.common import (
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    quat_from_axis_angle,
    quat_mul,
    quat_nlerp,
    quat_rotate,
    train_srt_policy,
    vessel_jaw_quat,
)


def test_1_full_cholecystectomy_teacher_randomized_seeds():
    """Verify 12-phase closed-loop cholecystectomy succeeds across randomized anatomies with 0 complications."""
    env = make_env(randomize_scale=0.0025, max_steps=420)
    assert isinstance(env, CholecystectomyEnv)
    for seed in (0, 1, 100):
        demo = collect_chole_demo(env, seed=seed, randomize_scale=0.0025)
        m = demo.metrics
        assert demo.is_success, f'Cholecystectomy teacher failed on seed {seed}: {m}'
        assert m['calot_fibers_intact'] <= 1
        assert m['duct_clips'] == 3
        assert m['artery_clips'] == 3
        assert m['duct_cleanly_divided']
        assert m['artery_cleanly_divided']
        assert m['bed_fibers_intact'] == 0
        assert m['blood_loss_ml'] == 0.0
        assert m['bile_leak_ml'] == 0.0
        assert not m['cbd_injured']
        assert m['tissue_tears'] == 0
        assert m['gb_extraction_mm'] >= 14.0
        assert demo.states.shape[1] == env.joint_dim
        assert demo.tactiles.shape[1] == 18
        assert demo.actions.shape[1] == 20


def test_2_unsafe_unclipped_cut_causes_hemorrhage_and_bile_leak():
    """Verify cutting unclipped cystic artery & duct causes real blood loss, bile leak, and fluid droplets."""
    sim, tel = run_unsafe_cut_demo(cut_artery=True, cut_duct=True, seed=0)
    assert tel['artery_cut']
    assert tel['duct_cut']
    assert not tel['artery_cleanly_divided']
    assert not tel['duct_cleanly_divided']
    assert tel['blood_loss_ml'] > 1.0
    assert tel['bile_leak_ml'] > 0.3
    dpos, dkind = sim.droplets()
    assert len(dpos) >= 20
    assert np.any(dkind == 0)  # arterial blood droplets
    assert np.any(dkind == 1)  # bile leak droplets


def test_3_cbd_injury_detection_and_render_smoke():
    """Verify clipping the forbidden Common Bile Duct triggers `cbd_injured` and 4-view renderer works."""
    env = CholecystectomyEnv(randomize_scale=0.0, max_steps=120)
    env.reset(seed=0)
    sim = env.sim
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
    cbd_mid = sim.vessel_state(0)['pos'][7].copy()
    p_r_cbd = cbd_mid - r_off

    p0 = env._inst_pos[1].copy()
    for k in range(1, 16):
        a = k / 15.0
        act = env.compute_relative_action((env._inst_pos[0], q_l, 1.0), (p0 * (1 - a) + p_r_cbd * a, q_r, 1.0))
        env.step(act, right_tool=TOOL_CLIP_APPLIER)
    # Close clip applier on CBD (4-frame physical crimp latch)!
    for _ in range(4):
        act = env.compute_relative_action((env._inst_pos[0], q_l, 1.0), (p_r_cbd, q_r, 0.0))
        _, _, _, _, info = env.step(act, right_tool=TOOL_CLIP_APPLIER)
    assert info['telemetry']['cbd_injured']
    assert not info['is_success']

    # Verify 4-view surgical quad renders cleanly with expected shape
    quad = render_chole_quad(sim, panel_w=160, panel_h=120, hud_lines=['CBD Safety Check'])
    assert quad.shape == (240, 320, 3)
    assert quad.dtype == np.uint8


def test_4_determinism_speed_and_hierarchical_srt_integration():
    """Verify bit-exact determinism, >150 FPS speed, and hierarchical SRT training + HLP tool-switching rollout."""
    def run_seeded():
        env = CholecystectomyEnv(randomize_scale=0.0025)
        obs, _ = env.reset(seed=7)
        rng = np.random.default_rng(11)
        t0 = time.perf_counter()
        for _ in range(60):
            act = np.zeros(20, dtype=np.float32)
            act[3:9] = [1, 0, 0, 0, 1, 0]
            act[13:19] = [1, 0, 0, 0, 1, 0]
            act[0:3] = rng.uniform(-0.2, 0.2, 3)
            act[10:13] = rng.uniform(-0.2, 0.2, 3)
            obs, _, _, _, _ = env.step(act, right_tool=TOOL_SCISSORS)
        fps = 60.0 / (time.perf_counter() - t0)
        return obs['joint_state'], obs['tactile'], fps

    j1, t1, fps = run_seeded()
    j2, t2, _ = run_seeded()
    assert np.array_equal(j1, j2)
    assert np.array_equal(t1, t2)
    assert fps > 150.0

    # End-to-end hierarchical SRT training + closed-loop rollout with autonomous HLP tool-switching
    env = CholecystectomyEnv(randomize_scale=0.0025, max_steps=420)
    demos = [collect_chole_demo(env, seed=s, randomize_scale=0.0025) for s in (0, 1)]
    ds = build_demo_dataset(demos, action_chunk_len = 8, pad_left_jaw = -1.0, pad_right_jaw = 1.0)
    te = build_orthogonal_command_embeds(len(CHOLE_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(CHOLE_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    srt = build_srt_policy(
        hierarchical = True,
        dim_joint = env.joint_dim,
        dim_tactile = 18,
        action_norm_stats = ds.action_norm_stats,
        task_commands = CHOLE_PHASES,
        corrective_commands = CHOLE_CORRECTIVE_COMMANDS,
        task_embeds = te,
        corrective_embeds = ce,
        dim = 64,
        encoder_depth = 2,
        decoder_depth = 2,
        heads = 4,
        dim_head = 16,
        action_chunk_len = 8,
        high_level_freq = 2,
        low_level_query_freq = 8,
        temporal_ensemble_k = None,
    )
    hist = train_srt_policy(srt, ds, hierarchical = True, steps = 25, batch_size = 16, lr = 2e-3, seed = 0)
    assert hist['low_level'][-1] < hist['low_level'][0]
    assert hist['high_level'][-1] < hist['high_level'][0]

    res = run_chole_rollout(srt, env, ds, seed = 100, tool_policy = 'hlp', max_steps = 24)
    assert res['steps'] == 24
    assert len(res['pred_phases']) == 24
    assert all(0 <= p < len(CHOLE_PHASES) for p in res['pred_phases'])


def test_5_articulated_jaw_mechanics_and_contact_physics():
    """Verify open-before-close gating, cross-vessel alignment, compliant pinch + slip,
    Maryland jaw-spreading dissection, and bimanual tool-tool collision."""
    def move_to(env, pl, ql, jl, pr, qr, jr, steps, tool):
        pl0, pr0 = env._inst_pos[0].copy(), env._inst_pos[1].copy()
        ql0, qr0 = env._inst_quat[0].copy(), env._inst_quat[1].copy()
        info, peak_rf, peak_rt = {}, 0.0, 0.0
        for k in range(1, steps + 1):
            a = k / steps
            act = env.compute_relative_action(
                (pl0 * (1 - a) + pl * a, quat_nlerp(ql0, ql, a), jl),
                (pr0 * (1 - a) + pr * a, quat_nlerp(qr0, qr, a), jr),
            )
            _, _, _, _, info = env.step(act, right_tool = tool)
            d1 = env.sim.instrument_state(1)
            peak_rf = max(peak_rf, float(np.linalg.norm(d1['force'])))
            peak_rt = max(peak_rt, float(np.linalg.norm(d1['torque'])))
        return info, peak_rf, peak_rt

    def straddle_duct(env, q_r, open_approach: bool):
        p_l, q_l = env._inst_pos[0].copy(), env._inst_quat[0].copy()
        fwd = quat_rotate(q_r, np.array([0.0, 0.0, 1.0]))
        bite = fwd * 0.0080
        tgt = env.sim.vessel_state(1)['pos'][7].copy()
        j_app = 1.0 if open_approach else 0.0
        move_to(env, p_l, q_l, 1.0, (tgt - fwd * 0.010) - bite, q_r, j_app, 10, TOOL_CLIP_APPLIER)
        info, rf_app, _ = move_to(env, p_l, q_l, 1.0, tgt - bite, q_r, j_app, 8, TOOL_CLIP_APPLIER)
        if not open_approach:
            return info, rf_app, 0.0
        live = env.sim.vessel_state(1)['pos'][7].copy()
        return move_to(env, p_l, q_l, 1.0, live - bite, q_r, 0.0, 6, TOOL_CLIP_APPLIER)

    env = CholecystectomyEnv(randomize_scale = 0.0, max_steps = 200)
    sim = env.sim

    # 1. open-before-close gate: closed clip applier deflects duct without clipping
    env.reset(seed = 0)
    q_al = vessel_jaw_quat(sim.vessel_state(1)['pos'], 7)
    info, rf_closed, _ = straddle_duct(env, q_al, open_approach = False)
    assert info['telemetry']['duct_clips'] == 0 and rf_closed > 0.01

    # 2. cross-vessel alignment gate: 90-deg misaligned refuses; aligned crimps cleanly
    env.reset(seed = 0)
    q_mis = quat_mul(q_al, quat_from_axis_angle([0.0, 0.0, 1.0], np.pi / 2.0))
    info, _, _ = straddle_duct(env, q_mis, open_approach = True)
    assert info['telemetry']['duct_clips'] == 0

    env.reset(seed = 0)
    info, rf_crimp, rt_crimp = straddle_duct(env, q_al, open_approach = True)
    assert info['telemetry']['duct_clips'] == 1 and rf_crimp > 0.05 and rt_crimp > 0.0

    # 3. multi-station compliant pinch grasp + Coulomb slip under weak clamp
    env.reset(seed = 0)
    q_l, p_r, q_r = env._inst_quat[0].copy(), env._inst_pos[1].copy(), env._inst_quat[1].copy()
    gb_com, gb_neck = sim.gb_com_and_neck()
    gp = 0.55 * gb_neck + 0.45 * gb_com + np.array([0.0, -0.002, 0.0])
    l_bite = quat_rotate(q_l, np.array([0.0, 0.0, 0.0085]))
    move_to(env, gp - l_bite, q_l, 1.0, p_r, q_r, 1.0, 12, TOOL_DISSECTOR)
    move_to(env, gp - l_bite, q_l, 0.0, p_r, q_r, 1.0, 5, TOOL_DISSECTOR)
    j0 = sim.jaw_state(0)
    assert j0['active_anchors'] >= 2 and j0['clamp_force'] > 0.1 and sim.instrument_state(0)['jaw'] > 0.03

    info, _, _ = move_to(env, (gp + np.array([0.022, -0.010, 0.014])) - l_bite, q_l, 0.42, p_r, q_r, 1.0, 18, TOOL_DISSECTOR)
    tel_slip = info['telemetry']
    assert tel_slip['grasp_slip_mm'] > 0.1 or tel_slip['grasp_slip_events'] > 0 or not tel_slip['left_grasping']

    # 4. Maryland jaw-spreading blunt dissection (closed insert -> open 0 -> 1 divides Calot fascia)
    env.reset(seed = 0)
    p_l = env._inst_pos[0].copy()
    fibs = sim.fibers()
    mids = fibs['ab'][fibs['intact'] & (fibs['kind'] == 0)].mean(axis = 1)
    calot_mid = mids[len(mids) // 2]
    r_bite = quat_rotate(q_r, np.array([0.0, 0.0, 0.0080]))
    move_to(env, p_l, q_l, 1.0, (calot_mid + np.array([0.0, -0.009, 0.0])) - r_bite, q_r, 0.0, 10, TOOL_DISSECTOR)
    info_before, _, _ = move_to(env, p_l, q_l, 1.0, calot_mid - r_bite, q_r, 0.0, 6, TOOL_DISSECTOR)
    info_after, _, _ = move_to(env, p_l, q_l, 1.0, calot_mid - r_bite, q_r, 1.0, 4, TOOL_DISSECTOR)
    assert info_after['telemetry']['dissect_spread_breaks'] >= 1
    assert info_after['telemetry']['calot_fibers_intact'] < info_before['telemetry']['calot_fibers_intact']

    # 5. tool-tool metallic collision produces opposing wrenches & increments tool_collisions
    env.reset(seed = 0)
    p_mid = 0.5 * (env._inst_pos[0] + env._inst_pos[1])
    had_opposing = False
    for _ in range(18):
        steps_lr = [p_mid - p for p in env._inst_pos]
        steps_lr = [d * min(1.0, 0.003 / max(float(np.linalg.norm(d)), 1e-9)) for d in steps_lr]
        act = env.compute_relative_action((env._inst_pos[0] + steps_lr[0], q_l, 0.0), (env._inst_pos[1] + steps_lr[1], q_r, 0.0))
        _, _, _, _, info_c = env.step(act, right_tool = TOOL_DISSECTOR)
        f0, f1 = sim.instrument_state(0)['force'], sim.instrument_state(1)['force']
        if np.linalg.norm(f0) > 0.1 and np.linalg.norm(f1) > 0.1 and float(np.dot(f0, f1)) < 0.0:
            had_opposing = True
    assert info_c['telemetry']['tool_collisions'] >= 1 and had_opposing


def test_6_volumetric_thermal_ablation_fracture_and_hook_cautery():
    """Verify monopolar L-hook volumetric FEM heating, ablation (GB bile / liver blood),
    lateral thermal CBD spread, electrocautery smoke, and mechanical tet stretch fracture."""
    env = CholecystectomyEnv(randomize_scale = 0.0, max_steps = 200)
    env.reset(seed = 0)
    sim = env.sim
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))

    # 1. Gallbladder dwell -> volumetric tet vaporization + bile leak + smoke + visual eschar
    verts, vorg, _, _ = sim.tissue_mesh()
    gb_front = verts[vorg == 1][np.argmin(verts[vorg == 1, 1])].copy()
    img_before = env.render()
    sim.set_instrument_instant(1, gb_front - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
    for _ in range(45):
        sim.set_instrument_target(1, gb_front - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
        sim.step(1)
    tel_gb = sim.telemetry()
    assert tel_gb['peak_tissue_temp'] > 120.0 and tel_gb['smoke_level'] > 0.2
    assert tel_gb['thermal_ablated_tets'] >= 1 and tel_gb['broken_tets'] >= 1
    assert tel_gb['bile_leak_ml'] > 0.1 and tel_gb['thermal_injuries'] >= 1
    assert not np.array_equal(img_before, env.render())

    # 2. Liver dwell -> parenchymal ablation + bleeding
    env.reset(seed = 0)
    verts, vorg, _, _ = sim.tissue_mesh()
    lv_cand = verts[(vorg == 0) & (verts[:, 0] < -0.005)]
    lv_front = lv_cand[np.argmin(lv_cand[:, 1])].copy()
    sim.set_instrument_instant(1, lv_front - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
    for _ in range(45):
        sim.set_instrument_target(1, lv_front - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
        sim.step(1)
    tel_lv = sim.telemetry()
    assert tel_lv['thermal_ablated_tets'] >= 1 and tel_lv['blood_loss_ml'] > 0.1 and tel_lv['thermal_injuries'] >= 1

    # 3. Lateral thermal CBD spread without direct mechanical contact
    env.reset(seed = 0)
    near_cbd = sim.vessel_state(0)['pos'][7] + np.array([0.0, -0.0042, 0.0])
    sim.set_instrument_instant(1, near_cbd - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
    for _ in range(5):
        sim.set_instrument_target(1, near_cbd - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
        sim.step(1)
    tel_cbd = sim.telemetry()
    assert tel_cbd['cbd_injured'] and tel_cbd['thermal_injuries'] >= 1

    # 4. Mechanical volumetric tet fracture under excessive traction
    env.reset(seed = 0)
    gb_com, gb_neck = sim.gb_com_and_neck()
    gp = 0.55 * gb_neck + 0.45 * gb_com
    l_bite = quat_rotate(q_l, np.array([0.0, 0.0, 0.0085]))
    sim.set_instrument_instant(0, gp - l_bite, q_l, 1.0, 0)
    sim.step(3)
    sim.set_instrument_target(0, gp - l_bite, q_l, 0.0, 0)
    sim.step(6)
    sim._core.set_params(sim._handle, 1.0 / 60.0, 12, 2, 0.0, 0.0, -2.5, 40.0)
    for k in range(40):
        sim.set_instrument_target(0, gp - l_bite + np.array([0.04, -0.05, 0.05]) * (k / 40.0), q_l, 0.0, 0)
        sim.step(1)
    tel_frac = sim.telemetry()
    assert tel_frac['broken_tets'] >= 1 and tel_frac['thermal_ablated_tets'] == 0 and tel_frac['tissue_tears'] >= 1
