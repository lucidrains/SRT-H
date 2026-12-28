import time

import numpy as np

from SRT_H.envs import (
    HERNIA_CORRECTIVE_COMMANDS,
    HERNIA_PHASES,
    HERNIA_PHASE_TO_RIGHT_TOOL,
    HERNIA_TOOL_DISSECTOR,
    HERNIA_TOOL_SCISSORS,
    HERNIA_TOOL_TACKER,
    InguinalHerniaEnv,
    collect_hernia_demo,
    hernia_expert_action,
    make_env,
    render_hernia_quad,
    run_unsafe_hernia_demo,
)
from SRT_H.envs.common import (
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    quat_from_z_dir,
    quat_nlerp,
    quat_rotate,
    train_srt_policy,
)
from SRT_H.envs.inguinal_hernia.eval_srt import run_hernia_rollout


def test_full_tapp_hernia_teacher_and_expert():
    env = make_env('inguinal_hernia', randomize_scale = 0.0022, max_steps = 460)
    assert isinstance(env, InguinalHerniaEnv)

    for seed in (0, 1, 100):
        demo = collect_hernia_demo(env, seed = seed, randomize_scale = 0.0022)
        m = demo.metrics
        assert demo.is_success, f'failed on seed {seed}: {m}'
        assert len(set(demo.phase_ids.tolist())) == len(HERNIA_PHASES)
        assert m['flap_fibers_intact'] == 0
        assert m['sac_fibers_intact'] <= 1 and m['sac_reduced']
        assert m['mesh_positioned'] and m['defect_coverage_frac'] >= 0.84 and m['mesh_spread_frac'] >= 0.80
        assert m['tack_cooper'] and m['tack_medial_sup'] and m['tack_lateral_sup']
        assert m['mesh_tacks'] >= 3 and m['flap_tacks'] >= 2 and m['flap_closed']
        assert m['unsafe_tacks'] == 0 and m['blood_loss_ml'] == 0.0
        assert not m['iliac_injured'] and not m['nerve_injured'] and not m['epigastric_injured'] and not m['cord_injured']
        assert m['tissue_tears'] == 0
        assert demo.states.shape[1] == env.joint_dim
        assert demo.tactiles.shape[1] == 18 and demo.actions.shape[1] == 20

    obs, info = env.reset(seed = 7)
    for _ in range(460):
        act, ph = hernia_expert_action(env)
        obs, _, term, trunc, info = env.step(act, right_tool = HERNIA_PHASE_TO_RIGHT_TOOL[ph])
        if term or trunc:
            break
    assert info['is_success']
    assert info['telemetry']['blood_loss_ml'] == 0.0
    assert info['telemetry']['unsafe_tacks'] == 0

    # Verify Direct Inguinal Hernia (Hesselbach's triangle, medial to Inferior Epigastric Vessels) & random mode
    env_dir = make_env('inguinal_hernia', randomize_scale = 0.0022, hernia_type = 'direct', max_steps = 360)
    env_dir.reset(seed = 0)
    epi_x = float(env_dir.sim.vessel_state(1)['pos'][4, 0])
    def_x = float(env_dir.sim.landmarks()['defect_center'][0])
    assert def_x < epi_x - 0.006, f'direct defect ({def_x:.4f}) must lie medial to inferior epigastric ({epi_x:.4f})'
    for seed in (0, 1, 100):
        d_dir = collect_hernia_demo(env_dir, seed = seed, randomize_scale = 0.0022, hernia_type = 'direct')
        assert d_dir.is_success and d_dir.metrics['is_direct'] and d_dir.metrics['hernia_type'] == 'direct'
        assert d_dir.metrics['blood_loss_ml'] == 0.0 and d_dir.metrics['unsafe_tacks'] == 0

    env_rnd = make_env('inguinal_hernia', randomize_scale = 0.0022, hernia_type = 'random', max_steps = 360)
    seen_types = set()
    for seed in range(6):
        d_r = collect_hernia_demo(env_rnd, seed = seed, randomize_scale = 0.0022, hernia_type = 'random')
        assert d_r.is_success and d_r.metrics['blood_loss_ml'] == 0.0
        seen_types.add(d_r.metrics['hernia_type'])
    assert seen_types == {'indirect', 'direct'}, f'expected both hernia types in random mode, got {seen_types}'


def test_triangle_of_doom_and_triangle_of_pain_safety():
    # 1. Tacking into both Triangle of Doom (External Iliac) and Triangle of Pain (Inguinal Nerves)
    sim_bad, tel_bad = run_unsafe_hernia_demo(tack_triangle_of_doom = True, tack_triangle_of_pain = True, seed = 0)
    assert tel_bad['iliac_injured'] and tel_bad['nerve_injured']
    assert tel_bad['unsafe_tacks'] == 2
    assert tel_bad['blood_loss_ml'] > 1.0
    assert not tel_bad['procedure_complete']
    assert len(sim_bad.droplets()) >= 20

    # 2. Isolated Triangle of Pain tack (no iliac bleed, purely nerve entrapment)
    _, tel_pain = run_unsafe_hernia_demo(tack_triangle_of_doom = False, tack_triangle_of_pain = True, seed = 0)
    assert tel_pain['nerve_injured'] and not tel_pain['iliac_injured']
    assert tel_pain['blood_loss_ml'] == 0.0 and tel_pain['unsafe_tacks'] == 1
    assert not tel_pain['procedure_complete']

    # 3. Inferior epigastric vessel tack injury
    env = InguinalHerniaEnv(randomize_scale = 0.0, max_steps = 180)
    env.reset(seed = 0)
    sim = env.sim
    q_tack = quat_from_z_dir(np.array([0.0, 0.99, 0.14]))
    fwd = quat_rotate(q_tack, np.array([0.0, 0.0, 1.0]))
    epi_pt = sim.vessel_state(1)['pos'][6].copy()
    p_l, q_l = env._inst_pos[0].copy(), env._inst_quat[0].copy()

    def move_r(target_tip, jaw, n):
        p0 = env._inst_pos[1].copy()
        q0 = env._inst_quat[1].copy()
        p1 = target_tip - fwd * 0.011
        for k in range(1, n + 1):
            a = k / n
            act = env.compute_relative_action((p_l, q_l, 1.0), (p0 * (1 - a) + p1 * a, quat_nlerp(q0, q_tack, a), jaw))
            _, _, _, _, info = env.step(act, right_tool = HERNIA_TOOL_TACKER)
        return info

    move_r(epi_pt - fwd * 0.010, 1.0, 12)
    move_r(epi_pt + fwd * 0.001, 1.0, 6)
    info = move_r(epi_pt + fwd * 0.001, 0.0, 6)
    move_r(epi_pt - fwd * 0.006, 1.0, 12)
    tel_epi = sim.telemetry()
    assert tel_epi['epigastric_injured'] and tel_epi['blood_loss_ml'] > 0.1 and not info['is_success']

    quad = render_hernia_quad(sim_bad, panel_w = 160, panel_h = 120, hud_lines = ['Safety Check'])
    assert quad.shape == (240, 320, 3) and quad.dtype == np.uint8


def test_bimanual_cloth_grasp_tacker_pins_and_tool_collision():
    """Verify bimanual dual-arm cloth grasping on polypropylene mesh, permanent tack pinning
    (mesh stays flat after release), and bimanual tool-tool metallic collision."""
    env = InguinalHerniaEnv(randomize_scale = 0.0, max_steps = 460)
    env.reset(seed = 0)
    sim = env.sim

    saw_bimanual_mesh = False
    cov_after_tacks = 0.0
    for _ in range(360):
        act, ph = hernia_expert_action(env)
        _, _, term, trunc, info = env.step(act, right_tool = HERNIA_PHASE_TO_RIGHT_TOOL[ph])
        t = info['telemetry']
        if t['left_grasp_target'] == 3 and t['right_grasp_target'] == 3:
            saw_bimanual_mesh = True
        if t['tack_cooper'] and t['tack_medial_sup'] and t['tack_lateral_sup'] and t['left_grasp_target'] != 3:
            cov_after_tacks = max(cov_after_tacks, t['defect_coverage_frac'])
        if term or trunc:
            break

    assert saw_bimanual_mesh, 'expected both arms simultaneously grasping mesh during bimanual unfurling'
    assert cov_after_tacks >= 0.85, f'mesh should stay flat over defect after release once tacked, got {cov_after_tacks:.2f}'
    assert info['is_success']

    # Verify bimanual tool-tool metallic capsule collision
    env.reset(seed = 0)
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    p_mid = 0.5 * (env._inst_pos[0] + env._inst_pos[1])
    for _ in range(22):
        steps_lr = [p_mid - p for p in env._inst_pos]
        steps_lr = [d * min(1.0, 0.0032 / max(float(np.linalg.norm(d)), 1e-9)) for d in steps_lr]
        act = env.compute_relative_action((env._inst_pos[0] + steps_lr[0], q_l, 0.0), (env._inst_pos[1] + steps_lr[1], q_r, 0.0))
        _, _, _, _, info_c = env.step(act, right_tool = HERNIA_TOOL_DISSECTOR)
    assert info_c['telemetry']['tool_collisions'] >= 1


def test_determinism_speed_and_srt_integration():
    def run_seeded(cloth_backend = 'auto'):
        env = InguinalHerniaEnv(randomize_scale = 0.0022, cloth_backend = cloth_backend)
        obs, _ = env.reset(seed = 7)
        rng = np.random.default_rng(19)
        t0 = time.perf_counter()
        for _ in range(60):
            act = np.zeros(20, dtype = np.float32)
            act[3:9] = [1, 0, 0, 0, 1, 0]
            act[13:19] = [1, 0, 0, 0, 1, 0]
            act[0:3] = rng.uniform(-0.2, 0.2, 3)
            act[10:13] = rng.uniform(-0.2, 0.2, 3)
            obs, _, _, _, _ = env.step(act, right_tool = HERNIA_TOOL_SCISSORS)
        return obs['joint_state'], obs['tactile'], 60.0 / (time.perf_counter() - t0), env.sim.cloth_backend

    j1, t1, fps, backend = run_seeded('auto')
    j2, t2, _, _ = run_seeded('auto')
    assert np.array_equal(j1, j2) and np.array_equal(t1, t2)
    min_fps = 25.0 if backend == 'nedo' else 150.0
    assert fps > min_fps, f'expected >{min_fps:.0f} FPS ({backend}), got {fps:.1f}'
    if backend == 'nedo':
        _, _, xpbd_fps, _ = run_seeded('xpbd')
        assert xpbd_fps > 150.0, f'expected >150 FPS (xpbd fallback), got {xpbd_fps:.1f}'

    env = InguinalHerniaEnv(randomize_scale = 0.0022, max_steps = 460)
    demos = [collect_hernia_demo(env, seed = s, randomize_scale = 0.0022) for s in (0, 1)]
    ds = build_demo_dataset(demos, action_chunk_len = 8, pad_left_jaw = -1.0, pad_right_jaw = 1.0)
    te = build_orthogonal_command_embeds(len(HERNIA_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(HERNIA_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    srt = build_srt_policy(
        hierarchical = True,
        dim_joint = env.joint_dim,
        dim_tactile = env.tactile_dim,
        action_norm_stats = ds.action_norm_stats,
        task_commands = HERNIA_PHASES,
        corrective_commands = HERNIA_CORRECTIVE_COMMANDS,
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

    res = run_hernia_rollout(srt, env, ds, seed = 100, tool_policy = 'hlp', max_steps = 24)
    assert res['steps'] == 24 and len(res['pred_phases']) == 24
    assert all(0 <= p < len(HERNIA_PHASES) for p in res['pred_phases'])
