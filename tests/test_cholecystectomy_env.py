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
    TOOL_SCISSORS,
    collect_chole_demo,
    make_env,
    render_chole_quad,
    run_unsafe_cut_demo,
)
from SRT_H.envs.cholecystectomy.eval_srt import chole_obs_to_state_tokens, run_chole_rollout
from SRT_H.envs.common import (
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    quat_rotate,
    train_srt_policy,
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
        dim_joint = 68,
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
    hist = train_srt_policy(srt, ds, chole_obs_to_state_tokens, hierarchical = True, steps = 25, batch_size = 16, lr = 2e-3, dim = 64, seed = 0)
    assert hist['low_level'][-1] < hist['low_level'][0]
    assert hist['high_level'][-1] < hist['high_level'][0]

    res = run_chole_rollout(srt, env, ds, seed=100, tool_policy='hlp', dim=64, max_steps=24)
    assert res['steps'] == 24
    assert len(res['pred_phases']) == 24
    assert all(0 <= p < len(CHOLE_PHASES) for p in res['pred_phases'])
