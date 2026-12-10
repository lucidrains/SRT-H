import time

import numpy as np

from SRT_H.envs import (
    APPEND_CORRECTIVE_COMMANDS,
    APPEND_PHASES,
    APPEND_PHASE_TO_RIGHT_TOOL,
    APPEND_TOOL_CAUTERY,
    APPEND_TOOL_ENDOLOOP,
    APPEND_TOOL_SCISSORS,
    AppendectomyEnv,
    append_expert_action,
    collect_append_demo,
    make_env,
    render_append_quad,
    run_hemostasis_demo,
    run_unsafe_append_demo,
)
from SRT_H.envs.appendectomy.eval_srt import append_obs_to_state_tokens, run_append_rollout
from SRT_H.envs.common import (
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    quat_rotate,
    train_srt_policy,
)

def test_full_appendectomy_teacher_and_expert():
    env = make_env('appendectomy', randomize_scale = 0.0025, max_steps = 440)
    assert isinstance(env, AppendectomyEnv)

    for seed in (0, 1, 100):
        demo = collect_append_demo(env, seed = seed, randomize_scale = 0.0025)
        m = demo.metrics
        assert demo.is_success, f'failed on seed {seed}: {m}'
        assert m['window_fibers_intact'] <= 1
        assert m['leaf_fibers_intact'] == 0
        assert m['artery_prox_sealed'] and m['artery_dist_sealed'] and m['artery_cleanly_divided']
        assert m['peak_artery_temp_c'] >= 70.0
        assert m['base_loops'] == 3 and m['base_cleanly_divided']
        assert m['appendix_in_bag'] and m['bag_closed'] and m['bag_extraction_mm'] >= 10.0
        assert m['blood_loss_ml'] == 0.0 and m['enteric_leak_ml'] == 0.0
        assert not m['cecum_injured'] and not m['ileocolic_injured']
        assert m['tissue_tears'] == 0 and m['thermal_injuries'] == 0
        assert demo.states.shape[1] == env.joint_dim
        assert demo.tactiles.shape[1] == 18 and demo.actions.shape[1] == 20

    obs, info = env.reset(seed = 7)
    for _ in range(440):
        act, ph = append_expert_action(env)
        obs, _, term, trunc, info = env.step(act, right_tool = APPEND_PHASE_TO_RIGHT_TOOL[ph])
        if term or trunc:
            break
    assert info['is_success']
    assert info['telemetry']['blood_loss_ml'] == 0.0
    assert info['telemetry']['enteric_leak_ml'] == 0.0

def test_unsafe_cut_and_active_hemostasis():
    sim, tel = run_unsafe_append_demo(cut_artery = True, cut_base = True, seed = 0)
    assert tel['artery_cut'] and tel['base_cut']
    assert not tel['artery_cleanly_divided'] and not tel['base_cleanly_divided']
    assert tel['blood_loss_ml'] > 1.0 and tel['enteric_leak_ml'] > 0.3
    dpos, dkind = sim.droplets()
    assert len(dpos) >= 20 and np.any(dkind == 0) and np.any(dkind == 1)

    sim_h, bleed_before, post_seal_delta = run_hemostasis_demo(seed = 0)
    assert bleed_before > 0.5 and post_seal_delta == 0.0
    assert sim_h.telemetry()['artery_cleanly_divided']

def test_organ_safety_and_render():
    env = AppendectomyEnv(randomize_scale = 0.0, max_steps = 120)
    env.reset(seed = 0)
    sim = env.sim
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))

    def touch(target_pt, tool):
        p_r = target_pt - r_off
        p0 = env._inst_pos[1].copy()
        for k in range(1, 16):
            a = k / 15.0
            act = env.compute_relative_action((env._inst_pos[0], q_l, 1.0), (p0 * (1 - a) + p_r * a, q_r, 1.0))
            env.step(act, right_tool = tool)
        for _ in range(5):
            act = env.compute_relative_action((env._inst_pos[0], q_l, 1.0), (p_r, q_r, 0.0))
            _, _, _, _, info = env.step(act, right_tool = tool)
        return info

    # thermal contact on cecum
    verts, v_org, _, _ = sim.tissue_mesh()
    cecum = verts[v_org == 0]
    info = touch(cecum[int(np.argmax(cecum[:, 0] - cecum[:, 1]))], APPEND_TOOL_CAUTERY)
    assert info['telemetry']['cecum_injured'] and info['telemetry']['thermal_injuries'] >= 1
    assert not info['is_success']

    # endoloop on protected ileocolic artery
    env.reset(seed = 0)
    info = touch(sim.vessel_state(0)['pos'][7].copy(), APPEND_TOOL_ENDOLOOP)
    assert info['telemetry']['ileocolic_injured'] and not info['is_success']

    quad = render_append_quad(sim, panel_w = 160, panel_h = 120, hud_lines = ['Safety Check'])
    assert quad.shape == (240, 320, 3) and quad.dtype == np.uint8

def test_determinism_speed_and_srt_integration():
    def run_seeded():
        env = AppendectomyEnv(randomize_scale = 0.0025)
        obs, _ = env.reset(seed = 7)
        rng = np.random.default_rng(11)
        t0 = time.perf_counter()
        for _ in range(60):
            act = np.zeros(20, dtype = np.float32)
            act[3:9] = [1, 0, 0, 0, 1, 0]
            act[13:19] = [1, 0, 0, 0, 1, 0]
            act[0:3] = rng.uniform(-0.2, 0.2, 3)
            act[10:13] = rng.uniform(-0.2, 0.2, 3)
            obs, _, _, _, _ = env.step(act, right_tool = APPEND_TOOL_SCISSORS)
        return obs['joint_state'], obs['tactile'], 60.0 / (time.perf_counter() - t0)

    j1, t1, fps = run_seeded()
    j2, t2, _ = run_seeded()
    assert np.array_equal(j1, j2) and np.array_equal(t1, t2)
    assert fps > 150.0

    env = AppendectomyEnv(randomize_scale = 0.0025, max_steps = 440)
    demos = [collect_append_demo(env, seed = s, randomize_scale = 0.0025) for s in (0, 1)]
    ds = build_demo_dataset(demos, action_chunk_len = 8, pad_left_jaw = 1.0, pad_right_jaw = -1.0)
    te = build_orthogonal_command_embeds(len(APPEND_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(APPEND_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    srt = build_srt_policy(
        hierarchical = True,
        dim_joint = env.joint_dim,
        dim_tactile = env.tactile_dim,
        action_norm_stats = ds.action_norm_stats,
        task_commands = APPEND_PHASES,
        corrective_commands = APPEND_CORRECTIVE_COMMANDS,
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
    hist = train_srt_policy(srt, ds, append_obs_to_state_tokens, hierarchical = True, steps = 25, batch_size = 16, lr = 2e-3, dim = 64, seed = 0)
    assert hist['low_level'][-1] < hist['low_level'][0]
    assert hist['high_level'][-1] < hist['high_level'][0]

    res = run_append_rollout(srt, env, ds, seed = 100, tool_policy = 'hlp', dim = 64, max_steps = 24)
    assert res['steps'] == 24 and len(res['pred_phases']) == 24
    assert all(0 <= p < len(APPEND_PHASES) for p in res['pred_phases'])
