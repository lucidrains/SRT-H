import time

import numpy as np

from SRT_H.envs import (
    VENTRAL_CORRECTIVE_COMMANDS,
    VENTRAL_PHASES,
    VENTRAL_PHASE_TO_RIGHT_TOOL,
    VENTRAL_TOOL_DISSECTOR,
    VENTRAL_TOOL_SCISSORS,
    VentralHerniaEnv,
    collect_ventral_demo,
    make_env,
    render_ventral_quad,
    run_unsafe_ventral_demo,
    ventral_expert_action,
)
from SRT_H.envs.common import (
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    train_srt_policy,
)
from SRT_H.envs.ventral_hernia.eval_srt import run_ventral_rollout


def test_full_ipom_plus_ventral_hernia_expert():
    env = make_env('ventral_hernia', randomize_scale = 0.0020, max_steps = 380)
    assert isinstance(env, VentralHerniaEnv)

    for seed in (0, 1, 100):
        demo = collect_ventral_demo(env, seed = seed, randomize_scale = 0.0020)
        m = demo.metrics
        assert demo.is_success, f'IPOM-Plus failed on seed {seed}: {m}'
        assert len(set(demo.phase_ids.tolist())) == len(VENTRAL_PHASES)
        assert m['adhesions_intact'] == 0 and m['bowel_reduced']
        assert m['fascial_stitches'] == 3 and m['fascia_closed'] and m['defect_gap_mm'] < 6.0
        assert m['mesh_positioned'] and m['defect_coverage_frac'] >= 0.84 and m['mesh_spread_frac'] >= 0.78
        assert m['inner_tacks'] == 2 and m['outer_tacks'] == 4 and m['double_crown_complete']
        assert m['unsafe_tacks'] == 0 and m['blood_loss_ml'] == 0.0 and m['enteric_leak_ml'] == 0.0
        assert not m['bowel_injured'] and not m['epigastric_injured']
        assert demo.states.shape[1] == env.joint_dim
        assert demo.tactiles.shape[1] == 18 and demo.actions.shape[1] == 20


def test_ipom_plus_enterotomy_and_epigastric_safety():
    sim_bad, tel_bad = run_unsafe_ventral_demo(injure_bowel = True, injure_epigastric = True, seed = 0)
    assert tel_bad['bowel_injured'] and tel_bad['epigastric_injured']
    assert tel_bad['enteric_leak_ml'] > 0.5 and tel_bad['blood_loss_ml'] > 0.5
    assert tel_bad['unsafe_tacks'] >= 1 and not tel_bad['procedure_complete']
    dr = sim_bad.droplets()
    assert len(dr['pos']) >= 20 and np.any(dr['is_enteric']) and np.any(~dr['is_enteric'])

    # Isolated enterotomy without epigastric bleeding
    _, tel_ent = run_unsafe_ventral_demo(injure_bowel = True, injure_epigastric = False, seed = 0)
    assert tel_ent['bowel_injured'] and not tel_ent['epigastric_injured']
    assert tel_ent['enteric_leak_ml'] > 0.5 and tel_ent['blood_loss_ml'] == 0.0

    quad = render_ventral_quad(sim_bad, panel_w = 160, panel_h = 120, hud_lines = ['IPOM-Plus Safety'])
    assert quad.shape == (240, 320, 3) and quad.dtype == np.uint8


def test_ipom_plus_fascial_closure_bimanual_mesh_and_tool_collision():
    env = VentralHerniaEnv(randomize_scale = 0.0, max_steps = 380)
    env.reset(seed = 0)
    init_gap = env.sim.telemetry()['defect_gap_mm']
    assert init_gap > 14.0

    saw_bimanual = False
    for _ in range(320):
        act, ph = ventral_expert_action(env)
        _, _, term, trunc, info = env.step(act, right_tool = VENTRAL_PHASE_TO_RIGHT_TOOL[ph])
        t = info['telemetry']
        if t['left_grasp_target'] == 2 and t['right_grasp_target'] == 2:
            saw_bimanual = True
        if term or trunc:
            break

    assert saw_bimanual, 'expected simultaneous dual-arm cloth grasping during composite mesh unfurling'
    assert info['is_success']
    assert info['telemetry']['defect_gap_mm'] < init_gap * 0.35

    # Verify bimanual tool-tool collision
    env.reset(seed = 0)
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    p_mid = 0.5 * (env._inst_pos[0] + env._inst_pos[1])
    for _ in range(22):
        steps_lr = [p_mid - p for p in env._inst_pos]
        steps_lr = [d * min(1.0, 0.0034 / max(float(np.linalg.norm(d)), 1e-9)) for d in steps_lr]
        act = env.compute_relative_action((env._inst_pos[0] + steps_lr[0], q_l, 0.0), (env._inst_pos[1] + steps_lr[1], q_r, 0.0))
        _, _, _, _, info_c = env.step(act, right_tool = VENTRAL_TOOL_DISSECTOR)
    assert info_c['telemetry']['tool_collisions'] >= 1


def test_ipom_plus_determinism_speed_and_srt_integration():
    def run_seeded():
        env = VentralHerniaEnv(randomize_scale = 0.0020)
        obs, _ = env.reset(seed = 5)
        rng = np.random.default_rng(13)
        t0 = time.perf_counter()
        for _ in range(60):
            act = np.zeros(20, dtype = np.float32)
            act[3:9] = [1, 0, 0, 0, 1, 0]
            act[13:19] = [1, 0, 0, 0, 1, 0]
            act[0:3] = rng.uniform(-0.2, 0.2, 3)
            act[10:13] = rng.uniform(-0.2, 0.2, 3)
            obs, _, _, _, _ = env.step(act, right_tool = VENTRAL_TOOL_SCISSORS)
        return obs['joint_state'], obs['tactile'], 60.0 / (time.perf_counter() - t0)

    j1, t1, fps = run_seeded()
    j2, t2, _ = run_seeded()
    assert np.array_equal(j1, j2) and np.array_equal(t1, t2)
    assert fps > 120.0, f'expected >120 FPS, got {fps:.1f}'

    env = VentralHerniaEnv(randomize_scale = 0.0020, max_steps = 380)
    demos = [collect_ventral_demo(env, seed = s, randomize_scale = 0.0020) for s in (0, 1)]
    ds = build_demo_dataset(demos, action_chunk_len = 8, pad_left_jaw = -1.0, pad_right_jaw = 1.0)
    te = build_orthogonal_command_embeds(len(VENTRAL_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(VENTRAL_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    srt = build_srt_policy(
        hierarchical = True,
        dim_joint = env.joint_dim,
        dim_tactile = env.tactile_dim,
        action_norm_stats = ds.action_norm_stats,
        task_commands = VENTRAL_PHASES,
        corrective_commands = VENTRAL_CORRECTIVE_COMMANDS,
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

    res = run_ventral_rollout(srt, env, ds, seed = 100, tool_policy = 'hlp', max_steps = 24)
    assert res['steps'] == 24 and len(res['pred_phases']) == 24
    assert all(0 <= p < len(VENTRAL_PHASES) for p in res['pred_phases'])
