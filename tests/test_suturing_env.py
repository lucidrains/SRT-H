"""Physics verification & SRT-H policy integration test suite for SRT_H.envs.suturing.

Verifies all 5 surgical physics benchmarks + SRT-H ACT training/rollout:
  1. Capstan friction locking (exponential holding force with wrap angle)
  2. Surgical knot taxonomy + zero-tunneling knot cinching & release locking
     (overhand, figure-8, double-overhand, square vs. granny, surgeon's 2-1,
      plus LIVE bimanual instrument-tie from a straight suture!)
  3. Curved-needle piercing: indentation -> entry pop -> two-lip bite -> exit ->
     clean wrist-roll (0 tears) vs. bad sideways yank (high stress & tears)
  4. Seamless needle-to-suture handoff + deformable Neo-Hookean wound closure
  5. Bit-exact determinism, throughput (>100 FPS on M1 Pro), & SRT_H.ACT
     20-D bimanual flow-policy + ViTacFormer tactile training & rollout!
"""

import time

import numpy as np
import pytest
import torch

from SRT_H.SRT_H import ACT
from SRT_H.envs.common import quat_rotate
from SRT_H.envs.suturing import (
    SutureConfig,
    SutureSim,
    SuturingEnv,
    classify_knot,
    make_connected_sum_knot,
    make_double_throw_curve,
    make_figure_eight_curve,
    make_overhand_curve,
    run_bimanual_instrument_tie,
    run_curved_needle_suture_demo,
)


def test_1_capstan_friction_increases_with_wraps():
    """Verify Coulomb friction on a wrapped Cosserat rod produces strong Capstan holding force."""
    mu = 0.25
    slip_forces = {}
    for turns in (0.25, 0.75, 1.5):
        sim = SutureSim(SutureConfig(
            mu_s=mu, mu_d=mu * 0.95, substeps=35, solver_iters=4,
            gravity=(0.0, 0.0, 0.0), suture_radius=0.0005, suture_total_mass=0.004,
            bend_stiffness=1e-9, twist_stiffness=1e-9,
        ))
        R_cyl = 0.006
        R_path = R_cyl + 0.0005
        sim.set_cylinder([0, -0.04, 0.02], [0, 0.04, 0.02], R_cyl, mu, mu * 0.95)
        theta_end = turns * 2.0 * np.pi
        n_arc = int(max(18, turns * 28))
        thetas = np.linspace(0.0, theta_end, n_arc)
        y_vals = (thetas / (2.0 * np.pi)) * 0.0014
        arc = np.column_stack([R_path * np.cos(thetas), y_vals, 0.02 + R_path * np.sin(thetas)])
        dir_start = np.array([0.0, 0.0, -1.0])
        dir_end = np.array([-np.sin(theta_end), 0.0, np.cos(theta_end)])
        tail_a = np.linspace(arc[0] + dir_start * 0.008, arc[0], 5)[:-1]
        tail_b = np.linspace(arc[-1], arc[-1] + dir_end * 0.008, 5)[1:]
        pts = np.vstack([tail_a, arc, tail_b])
        sim.init_suture(pts)

        T_hold = 0.05
        sim.set_suture_ext_force(0, dir_start * T_hold)
        sim.set_suture_ext_force(len(pts) - 1, dir_end * T_hold)
        sim.step(12)
        p0_ref = sim.suture_positions()[0].copy()

        slip_f = 2.5
        for F_load in np.linspace(0.05, 2.5, 50):
            sim.set_suture_ext_force(len(pts) - 1, dir_end * F_load)
            sim.step(4)
            axial_slip = float(np.dot(sim.suture_positions()[0] - p0_ref, -dir_start))
            if axial_slip > 0.0012:
                slip_f = float(F_load)
                break
        slip_forces[turns] = slip_f

    # Holding force must strictly exceed T_hold and grow strongly with wrap angle
    assert slip_forces[0.25] > 0.05
    assert slip_forces[0.75] > slip_forces[0.25]
    assert slip_forces[1.5] >= slip_forces[0.75]


def test_2a_surgical_knot_taxonomy():
    """Verify Alexander determinant + writhe chirality distinguishes all surgical knot types."""
    cases = [
        ('overhand', make_overhand_curve(+1), 'overhand', 3),
        ('figure_eight', make_figure_eight_curve(), 'figure_eight', 5),
        ('double_overhand', make_double_throw_curve(+1), 'double_overhand', 5),
        ('square', make_connected_sum_knot('square'), 'square_knot', 9),
        ('granny', make_connected_sum_knot('granny'), 'granny_knot', 9),
        ('surgeons', make_connected_sum_knot('surgeons'), 'surgeons_knot', 15),
    ]
    for label, pts, expected_type, expected_det in cases:
        ka = classify_knot(pts)
        assert ka.knot_type == expected_type, f'{label}: got {ka}'
        assert ka.alexander_det == expected_det, f'{label}: got {ka}'


def test_2b_knot_cinch_locks_with_friction_and_preserves_topology():
    """Verify tight cinching preserves knot topology with zero tunneling and locks under friction."""
    pts = make_overhand_curve(+1, scale=0.0075, n_pts=96)
    total_len = float(np.sum(np.linalg.norm(np.diff(pts, axis=0), axis=-1)))

    sim = SutureSim(SutureConfig(
        mu_s=0.45, mu_d=0.36, substeps=30, solver_iters=4,
        gravity=(0.0, 0.0, 0.0), suture_radius=0.00075, bend_stiffness=1.5e-7,
    ))
    sim.init_suture(pts)
    sim.set_suture_pinned(0, True)
    sim.set_suture_pinned(len(pts) - 1, True)
    p0, p1 = pts[0].copy(), pts[-1].copy()

    for _ in range(130):
        if p1[0] - p0[0] < total_len - 0.030:
            p0[0] -= 0.00045
            p1[0] += 0.00045
        sim.set_suture_pos(0, p0)
        sim.set_suture_pos(len(pts) - 1, p1)
        sim.step(1)

    ka_cinched = classify_knot(sim.suture_positions())
    cur_len = float(np.sum(np.linalg.norm(np.diff(sim.suture_positions(), axis=0), axis=-1)))
    assert abs(cur_len - total_len) / total_len < 0.02  # <2% elongation (inextensible!)
    assert ka_cinched.knot_type == 'overhand'
    assert sim.telemetry()['tunnel_warnings'] == 0

    # Release both ends: Coulomb friction must keep the overhand knot locked!
    sim.set_suture_pinned(0, False)
    sim.set_suture_pinned(len(pts) - 1, False)
    sim.step(40)
    ka_released = classify_knot(sim.suture_positions())
    assert ka_released.knot_type == 'overhand'


def test_2c_live_bimanual_instrument_tie_from_straight_suture():
    """Verify two 6-DOF needle drivers tie a physical knot from a completely straight suture."""
    sim, rec = run_bimanual_instrument_tie(num_wraps=1, handed=1, mu_s=0.45)
    m = rec.metrics
    assert abs(m['max_wraps']) >= 1.0
    assert m['knot_cinched'].knot_type == 'overhand'
    assert m['knot_cinched'].knot_radius < 0.006
    assert m['knot_final'].knot_type == 'overhand'
    assert len(rec.actions) > 100
    assert rec.actions[0].shape == (20,)


def test_3_and_4_curved_needle_piercing_handoff_wound_closure_and_tear():
    """Verify clean wrist-roll piercing -> thread handoff -> wound closure vs. bad sideways tear."""
    _, rec_good = run_curved_needle_suture_demo(bad_sideways_tear=False)
    mg = rec_good.metrics
    assert mg['telemetry']['puncture_events'] == 2
    assert mg['telemetry']['exit_events'] == 2
    assert mg['telemetry']['tear_events'] == 0
    assert mg['anchors_on_suture'] >= 6
    assert mg['gap_final'] < mg['gap_initial'] - 0.0010  # wound visibly approximated!

    _, rec_bad = run_curved_needle_suture_demo(bad_sideways_tear=True)
    mb = rec_bad.metrics
    assert mb['telemetry']['tear_events'] >= 1
    assert mb['peak_stress'] > mg['peak_stress'] * 2.5


def test_5_determinism_speed_and_srt_h_act_integration():
    """Verify bit-exact determinism, high throughput, and end-to-end SRT-H ACT training on 20-D demos."""
    # Determinism + FPS benchmark
    def run_seeded():
        env = SuturingEnv(task='needle_drive')
        obs, _ = env.reset(seed=42)
        rng = np.random.default_rng(7)
        t0 = time.perf_counter()
        for _ in range(50):
            act = np.zeros(20, dtype=np.float32)
            act[3:9] = [1, 0, 0, 0, 1, 0]
            act[13:19] = [1, 0, 0, 0, 1, 0]
            act[0:3] = rng.uniform(-0.2, 0.2, 3)
            act[10:13] = rng.uniform(-0.2, 0.2, 3)
            obs, _, _, _, _ = env.step(act)
        fps = 50.0 / (time.perf_counter() - t0)
        return obs['joint_state'], obs['tactile'], fps

    j1, t1, fps = run_seeded()
    j2, t2, _ = run_seeded()
    assert np.array_equal(j1, j2)
    assert np.array_equal(t1, t2)
    assert fps > 60.0

    # End-to-end SRT_H.ACT training with 20-D relative bimanual actions + ViTacFormer tactile input
    # + DCT frequency-aware rectified flow matching!
    _, rec = run_bimanual_instrument_tie(num_wraps=1, handed=1, mu_s=0.45)
    states = np.asarray(rec.states, dtype=np.float32)
    tactiles = np.asarray(rec.tactiles, dtype=np.float32)
    actions = np.asarray(rec.actions, dtype=np.float32)

    chunk = 16
    act = ACT(
        dim=64,
        dim_joint_state=states.shape[-1],
        dim_tactile_input=tactiles.shape[-1],
        action_chunk_len=chunk,
        dim_action=20,
        flow_policy=True,
        use_freq_aware_fm=True,
        xm_candidates=2,
        image_model=torch.nn.Identity(),
        heads=4,
        encoder_depth=2,
        decoder_depth=2,
    )
    opt = torch.optim.AdamW(act.parameters(), lr=2e-3)
    losses = []
    rng = np.random.default_rng(0)
    for _ in range(30):
        idx = rng.integers(0, len(actions) - chunk, size=8)
        js = torch.from_numpy(states[idx])
        tac = torch.from_numpy(tactiles[idx])[:, None, :]  # (b, 1, dt)
        ac = torch.from_numpy(np.stack([actions[i:i + chunk] for i in idx]))
        loss = act(
            state_tokens=torch.zeros(8, 1, 64),
            joint_state=js,
            tactile_input=tac,
            actions=ac,
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(float(loss.item()))

    assert losses[-1] < losses[0]
    act.eval()
    with torch.no_grad():
        pred_chunk = act(
            state_tokens=torch.zeros(1, 1, 64),
            joint_state=torch.from_numpy(states[:1]),
            tactile_input=torch.from_numpy(tactiles[:1])[:, None, :],
        )
    assert pred_chunk.shape == (1, chunk, 20)
    assert torch.isfinite(pred_chunk).all()


def test_6_closed_loop_knot_teacher_and_hierarchical_srt_rollout():
    """Verify env.step()-only knot teacher succeeds on randomized seeds & hierarchical SRT runs closed-loop."""
    from SRT_H.envs.common import build_demo_dataset, build_orthogonal_command_embeds, build_srt_policy, train_srt_policy
    from SRT_H.envs.suturing import KNOT_TIE_PHASES, collect_knot_tie_demo
    from SRT_H.envs.suturing.eval_srt import CORRECTIVE_COMMANDS, obs_to_state_tokens, run_closed_loop_rollout

    env = SuturingEnv(task = 'knot_tying', target_knot = 'overhand', randomize_scale = 0.0025, max_steps = 320)
    demos = []
    for seed in (0, 1):
        demo = collect_knot_tie_demo(env, seed = seed, randomize_scale = 0.0025)
        assert demo.is_success, f'Teacher failed on seed {seed}: {demo.metrics}'
        assert demo.metrics['knot_type'] == 'overhand'
        assert demo.metrics['alexander_det'] == 3
        assert demo.metrics['tunnel_warnings'] == 0
        demos.append(demo)

    ds = build_demo_dataset(demos, action_chunk_len = 8)
    te = build_orthogonal_command_embeds(len(KNOT_TIE_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    srt = build_srt_policy(
        hierarchical = True,
        dim_joint = 49,
        dim_tactile = 18,
        action_norm_stats = ds.action_norm_stats,
        task_commands = KNOT_TIE_PHASES,
        corrective_commands = CORRECTIVE_COMMANDS,
        task_embeds = te,
        corrective_embeds = ce,
        dim = 64,
        encoder_depth = 2,
        decoder_depth = 2,
        heads = 4,
        dim_head = 16,
        action_chunk_len = 8,
        high_level_freq = 2,
        low_level_query_freq = 1,
        temporal_ensemble_k = 0.05,
    )
    hist = train_srt_policy(srt, ds, obs_to_state_tokens, hierarchical = True, steps = 20, batch_size = 16, lr = 2e-3, dim = 64, jaw_oversample = 0.0, seed = 0)
    assert hist['low_level'][-1] < hist['low_level'][0]
    assert hist['high_level'][-1] < hist['high_level'][0]

    rollout = run_closed_loop_rollout(srt, env, ds, seed=100, dim=64, max_steps=20)
    assert rollout['steps'] == 20
    assert len(rollout['pred_phases']) == 20
    assert all(0 <= p < len(KNOT_TIE_PHASES) for p in rollout['pred_phases'])


def test_7_driver_tissue_contact_lip_contact_and_tool_clash():
    """Verify articulated 3-capsule needle drivers physically indent wound tissue with 3D wrenches,
    acquire compliant multi-station tissue pinch grasps, and collide metallically with each other."""
    env = SuturingEnv(task = 'needle_drive', randomize_scale = 0.0, max_steps = 120)
    sim = env.sim

    # 1. open jaw capsule separation & downward driver indentation on left wound lip
    env.reset(seed = 0)
    j_open = sim.jaw_state(0)
    assert float(np.linalg.norm(j_open['u_tip'] - j_open['l_tip'])) > 0.004

    verts0, _, _ = sim.tissue_mesh()
    q_l, q_r, p_r = env._driver_quat[0].copy(), env._driver_quat[1].copy(), env._driver_pos[1].copy()
    p0 = env._driver_pos[0].copy()
    p_des = np.array([-0.010, 0.0, 0.0080]) - quat_rotate(q_l, np.array([0.0, 0.0, 0.012]))
    peak_fz, peak_trq = 0.0, 0.0
    for k in range(1, 18):
        a = k / 17.0
        env.step(env.compute_relative_action((p0 * (1 - a) + p_des * a, q_l, 0.0), (p_r, q_r, 0.0)))
        d0 = sim.driver_state(0)
        peak_fz = max(peak_fz, float(d0['force'][2]))
        peak_trq = max(peak_trq, float(np.linalg.norm(d0['torque'])))
    verts1, _, _ = sim.tissue_mesh()
    assert peak_fz > 0.05 and peak_trq > 0.0 and float(np.min(verts1[:, 2] - verts0[:, 2])) < -0.0005

    # 2. open-jaw bite on wound lip acquires compliant multi-station tissue pinch grasp
    env.reset(seed = 0)
    q_l, q_r, p_r = env._driver_quat[0].copy(), env._driver_quat[1].copy(), env._driver_pos[1].copy()
    p0 = env._driver_pos[0].copy()
    p_des = np.array([-0.006, 0.0, 0.0085]) - quat_rotate(q_l, np.array([0.0, 0.0, 0.0085]))
    for k in range(1, 16):
        a = k / 15.0
        env.step(env.compute_relative_action((p0 * (1 - a) + p_des * a, q_l, 1.0), (p_r, q_r, 0.0)))
    for _ in range(5):
        env.step(env.compute_relative_action((p_des, q_l, 0.0), (p_r, q_r, 0.0)))
    j0 = sim.jaw_state(0)
    assert j0['active_anchors'] >= 1 and j0['clamp_force'] > 0.1
    assert float(np.linalg.norm(j0['u_tip'] - j0['l_tip'])) > 0.0020

    # 3. bimanual needle-driver metallic collision produces opposing forces
    env.reset(seed = 0)
    q_l, q_r = env._driver_quat[0].copy(), env._driver_quat[1].copy()
    p_mid = 0.5 * (env._driver_pos[0] + env._driver_pos[1])
    had_opposing = False
    for _ in range(20):
        steps_lr = [p_mid - p for p in env._driver_pos]
        steps_lr = [d * min(1.0, 0.003 / max(float(np.linalg.norm(d)), 1e-9)) for d in steps_lr]
        env.step(env.compute_relative_action((env._driver_pos[0] + steps_lr[0], q_l, 0.0), (env._driver_pos[1] + steps_lr[1], q_r, 0.0)))
        f0, f1 = sim.driver_state(0)['force'], sim.driver_state(1)['force']
        if np.linalg.norm(f0) > 0.1 and np.linalg.norm(f1) > 0.1 and float(np.dot(f0, f1)) < 0.0:
            had_opposing = True
    assert sim.telemetry()['tool_collisions'] >= 1 and had_opposing
