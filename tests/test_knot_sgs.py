from __future__ import annotations

import numpy as np
import torch

from suture_warp.assets import RCM_LEFT, RCM_RIGHT, SKIN_CENTER, SKIN_TOP
from suture_warp.env import dvrk_fk_batch
from suture_warp.knot_composer import (
    HI_ACT_DIM,
    HI_GOAL_DIM,
    HI_OBS_DIM,
    BatchedSkillComposerEnv,
    HierarchicalComposerPolicy,
    KnotActorCritic,
    KnotSkillBank,
    decode_manager_goals,
    load_atomic_ckpt,
    load_composer_ckpt,
    save_knot_ckpt,
)
from suture_warp.knot_env import (
    ACT_DIM,
    ATOMIC_SKILLS,
    JAW_OPEN,
    OBS_DIM,
    R_TO_L,
    R_VERT,
    BimanualKnotEnv,
    apply_knot_delta,
    make_dvrk_ctrl,
    mirror_action,
    mirror_obs,
    needle_arc_pose_l2r,
    needle_collision_free_batch,
    sample_atomic_reset_state,
    sample_compose_reset_state,
)
from suture_warp.knot_physics import BatchedKnotPhysics, KnotPhysicsConfig, N_NODES, is_threaded_through_skin_batch
from suture_warp.knot_render import DynamicSuturePBRScene
from suture_warp.topology import (
    classify_knot,
    make_connected_sum_curve,
    make_figure_eight_curve,
    make_torus_2_q_curve,
)


def test_alexander_polynomial_taxonomy():
    straight = np.column_stack([np.linspace(-0.05, 0.05, 48), np.zeros(48), np.full(48, 0.03)])
    assert classify_knot(straight).knot_type == 'unknot'

    ov_r = classify_knot(make_torus_2_q_curve(3, handed = +1))
    ov_l = classify_knot(make_torus_2_q_curve(3, handed = -1))
    assert ov_r.knot_type == 'overhand' and ov_r.alexander_det == 3 and ov_r.alexander_poly == (1, -1, 1)
    assert ov_l.knot_type == 'overhand' and ov_l.writhe == -ov_r.writhe

    f8 = classify_knot(make_figure_eight_curve())
    assert f8.knot_type == 'figure_eight' and f8.alexander_det == 5 and f8.alexander_poly == (1, -3, 1)

    d_ov = classify_knot(make_torus_2_q_curve(5, handed = +1))
    assert d_ov.knot_type == 'double_overhand' and d_ov.alexander_det == 5 and d_ov.alexander_poly == (1, -1, 1, -1, 1)

    assert classify_knot(make_torus_2_q_curve(7, handed = +1)).knot_type == 'triple_overhand'
    sq = classify_knot(make_connected_sum_curve([(1, +1), (1, -1)]))
    assert sq.knot_type == 'square_knot' and sq.alexander_det == 9 and sq.alexander_poly == (1, -2, 3, -2, 1)
    gr = classify_knot(make_connected_sum_curve([(1, +1), (1, +1)]))
    assert gr.knot_type == 'granny_knot' and gr.alexander_det == 9 and abs(gr.writhe) >= 4
    surg = classify_knot(make_connected_sum_curve([(2, +1), (1, -1)]))
    assert surg.knot_type == 'surgeons_knot' and surg.alexander_det == 15
    assert surg.alexander_poly == (1, -2, 3, -3, 3, -2, 1)
    assert classify_knot(make_connected_sum_curve([(2, +1), (2, -1)])).knot_type == 'double_square_knot'
    assert classify_knot(make_connected_sum_curve([(2, +1), (1, -1), (1, +1)])).knot_type == 'surgeons_211'


def test_metal_xpbd_determinism_and_zero_tunnel_lock():
    cfg = KnotPhysicsConfig(substeps = 24, solver_iters = 4)
    pts = make_torus_2_q_curve(
        3, handed = +1, scale = 0.008, z_height = 0.042, tail_len = 0.032, n_pts = N_NODES,
    ).astype(np.float32)

    def run_once():
        sim = BatchedKnotPhysics(n_envs = 2, config = cfg)
        for w in range(2):
            sim.set_suture(w, pts)
        fr = np.zeros((2, 20), dtype = np.float32)
        fr[:, 0:3], fr[:, 3:6], fr[:, 6:9] = [-0.08, 0., 0.10], [-0.08, 0., 0.09], [-0.08, 0., 0.08]
        fr[:, 9:12], fr[:, 12:15], fr[:, 15:18] = [+0.08, 0., 0.10], [+0.08, 0., 0.09], [+0.08, 0., 0.08]
        fr[:, 18:20] = 1.0
        sim.set_driver_frames(slice(None), fr)
        tot_tun = sum(int(sim.step(fr)[3].sum()) for _ in range(25))
        return sim.pos[0].copy(), tot_tun

    pos_a, tun_a = run_once()
    pos_b, tun_b = run_once()
    assert np.allclose(pos_a, pos_b, atol = 1e-6)
    assert tun_a == 0 and tun_b == 0
    assert classify_knot(pos_a).knot_type == 'overhand'


def test_porcine_dermal_bridge_needle_and_jaw_collision():
    rng = np.random.default_rng(7)
    env = BimanualKnotEnv(n_envs = 4, max_steps = 40, task = 'compose')
    env.reset_all(lambda: (0, sample_compose_reset_state(rng, w = 1.0, target_topo = 'skin_overhand', dr = False)))
    assert np.all(env.sim.inv_mass > 0.0)
    assert np.all(is_threaded_through_skin_batch(env.sim.pos, env.dermal_xy))
    up_pull = np.zeros((4, ACT_DIM), dtype = np.float32)
    up_pull[:, 2] = 0.8
    for _ in range(20):
        env.step(up_pull, auto_reset = False)
    assert np.all(is_threaded_through_skin_batch(env.sim.pos, env.dermal_xy))
    assert int(env.ep_tunnels.sum()) == 0

    cxy = np.array([[SKIN_CENTER[0], SKIN_CENTER[1]]], dtype = np.float32)
    for phi in (70., 40., -25., -96., -180., -260.):
        p_n, R_n = needle_arc_pose_l2r(phi, cxy[0])
        assert needle_collision_free_batch(p_n[None], R_n[None], cxy)[0]
    p_mid, R_mid = needle_arc_pose_l2r(-40., cxy[0])
    p_bad = p_mid.copy()
    p_bad[2] += 0.0042
    assert not needle_collision_free_batch(p_bad[None], R_mid[None], cxy)[0]

    ctrl = make_dvrk_ctrl(
        np.array([SKIN_CENTER[0] - 0.01, 0., SKIN_TOP + 0.005], dtype = np.float32), R_VERT, JAW_OPEN,
        np.array([SKIN_CENTER[0] + 0.01, 0., SKIN_TOP + 0.005], dtype = np.float32), R_TO_L, JAW_OPEN,
    )[None]
    push_down = np.zeros((1, ACT_DIM), dtype = np.float32)
    push_down[:, [2, 9]] = -1.0
    for _ in range(10):
        ctrl = apply_knot_delta(ctrl, push_down)
    pl, _ = dvrk_fk_batch(RCM_LEFT, ctrl[:, 0:6])
    pr, _ = dvrk_fk_batch(RCM_RIGHT, ctrl[:, 8:14])
    assert pl[0, 2] >= SKIN_TOP + 0.003 and pr[0, 2] >= SKIN_TOP + 0.003


def test_no_hardcoded_inductive_bias_audit():
    """Verify uniform 14-DoF action space, unmasked manager skill logits, and zero goal overrides."""
    rng = np.random.default_rng(7)
    bank = KnotSkillBank({s: KnotActorCritic(OBS_DIM, ACT_DIM) for s in ATOMIC_SKILLS})
    mgr = HierarchicalComposerPolicy()

    # Manager must assign non-zero probability to ALL skills regardless of gripper contact bits (no precondition masks)
    obs_none = torch.zeros(1, HI_OBS_DIM)
    obs_one = obs_none.clone()
    obs_one[0, 10] = 1.0
    obs_both = obs_one.clone()
    obs_both[0, 22] = 1.0
    for o in (obs_none, obs_one, obs_both):
        probs = mgr.dists_and_value(o)[0].probs[0]
        assert torch.all(probs > 0.05), f'Hardcoded skill precondition mask detected: {probs}'

    # Composer must forward Manager's exact decoded goals verbatim without skill-specific overwrites
    cenv = BatchedSkillComposerEnv(bank, n_envs = 4, max_macro_steps = 4, macro_k = 1, target_topo = 'overhand')
    cenv.reset_all(lambda: (0, sample_compose_reset_state(rng, w = 1.0, target_topo = 'overhand', dr = False)))
    hi_act = np.zeros((4, HI_ACT_DIM), dtype = np.float32)
    hi_act[:, 0] = [0., 1., 2., 3.]
    hi_act[:, 2:] = rng.uniform(-0.8, 0.8, (4, HI_GOAL_DIM)).astype(np.float32)
    expected = decode_manager_goals(hi_act[:, 2:], origin = cenv.env.work_origin)
    cenv.step(hi_act, auto_reset = False)
    assert np.allclose(cenv.env.goal_a, expected['goal_a'])
    assert np.allclose(cenv.env.goal_b, expected['goal_b'])
    assert np.array_equal(cenv.env.node_a, expected['node_a'])
    assert np.array_equal(cenv.env.node_b, expected['node_b'])
    assert np.allclose(cenv.env.target_turns, expected['target_turns'])

    # All compose targets must be genuinely unknotted at w = 1.0
    for topo in ('overhand', 'double_overhand', 'figure_eight', 'skin_overhand'):
        st = sample_compose_reset_state(rng, w = 1.0, target_topo = topo, dr = False)
        assert classify_knot(st.pos).knot_type == 'unknot', f'{topo} was pre-knotted at w = 1.0!'


def test_bilateral_mirror_symmetry_and_atomic_skills():
    rng = np.random.default_rng(123)
    act = rng.uniform(-1., 1., (8, ACT_DIM)).astype(np.float32)
    assert np.allclose(mirror_action(mirror_action(act)), act, atol = 1e-6)

    for skill in ATOMIC_SKILLS + ('skin_stitch',):
        env = BimanualKnotEnv(n_envs = 8, max_steps = 20, task = skill)
        draw = lambda s = skill: (0, sample_atomic_reset_state(rng, w = 0.2, skill = s, dr = True))
        obs = env.reset_all(draw)
        assert obs.shape == (8, OBS_DIM) and np.all(np.isfinite(obs))
        if skill in ATOMIC_SKILLS:
            assert np.allclose(mirror_obs(mirror_obs(obs)), obs, atol = 1e-5)
        for _ in range(5):
            obs, rew, _, _ = env.step(rng.uniform(-1., 1., (8, ACT_DIM)).astype(np.float32), draw)
            assert obs.shape == (8, OBS_DIM) and np.all(np.isfinite(obs))
            assert np.all((rew == 0.) | (rew == 1.))


def test_hierarchical_composer_env_and_checkpoints(tmp_path):
    rng = np.random.default_rng(99)
    bank = KnotSkillBank({s: KnotActorCritic(OBS_DIM, ACT_DIM) for s in ATOMIC_SKILLS})
    p_atom = tmp_path / 'wind.pt'
    save_knot_ckpt(bank.get('wind'), p_atom, kind = 'atomic', name = 'wind')
    pol_re, meta_re = load_atomic_ckpt(p_atom)
    assert pol_re.act_dim == ACT_DIM and pol_re.arch == 'hyperbolic' and meta_re['name'] == 'wind'
    assert len(pol_re.curvature_parameters()) == 2

    for arch, hk in [
        ('hyperbolic', dict(hyp_mode = 'hyperplane', hyp_hybrid = False, residual = True, use_rmsnorm = True)),
        ('hyperbolic', dict(hyp_mode = 'hyperplane', hyp_hybrid = True, curvature = 0.25)),
        ('hyperbolic', dict(hyp_mode = 'antipodal', curvature = 0.25)),
        ('resnorm', None),
    ]:
        mgr = HierarchicalComposerPolicy(arch = arch, hyp_kwargs = hk)
        p_mgr = tmp_path / f'mgr_{arch}.pt'
        save_knot_ckpt(mgr, p_mgr, kind = 'composer', name = 'overhand')
        mgr_re, meta_m = load_composer_ckpt(p_mgr)
        assert meta_m['name'] == 'overhand' and mgr_re.arch == arch
        if arch == 'hyperbolic':
            assert len(mgr_re.curvature_parameters()) == 2

    mgr = HierarchicalComposerPolicy()
    p_mgr = tmp_path / 'mgr.pt'
    save_knot_ckpt(mgr, p_mgr, kind = 'composer', name = 'overhand')
    mgr_re, meta_m = load_composer_ckpt(p_mgr)
    assert meta_m['name'] == 'overhand'

    cenv = BatchedSkillComposerEnv(bank, n_envs = 8, max_macro_steps = 6, macro_k = 4, target_topo = 'overhand')
    draw = lambda: (0, sample_compose_reset_state(rng, w = 0.0, target_topo = 'overhand', dr = True))
    hi_obs = cenv.reset_all(draw)
    assert hi_obs.shape == (8, HI_OBS_DIM) and np.all(np.isfinite(hi_obs))

    hi_act, lp1, val1 = mgr_re.act(torch.from_numpy(hi_obs), deterministic = False)
    assert hi_act.shape == (8, HI_ACT_DIM)
    lp2, s_ent, m_ent, g_ent, val2 = mgr_re.evaluate_actions(torch.from_numpy(hi_obs), hi_act)
    assert torch.allclose(lp1, lp2, atol = 1e-5) and torch.allclose(val1, val2, atol = 1e-5)
    assert float((s_ent + m_ent + g_ent).mean().item()) > 0.0

    hi_obs2, rew, _, _ = cenv.step(hi_act.numpy(), draw)
    assert hi_obs2.shape == (8, HI_OBS_DIM) and np.all(np.isfinite(hi_obs2))
    assert np.all((rew == 0.) | (rew == 1.))


def test_pbr_dynamic_suture_renderer():
    scene = DynamicSuturePBRScene(height = 144, width = 192)
    pts = make_torus_2_q_curve(3, handed = +1, scale = 0.008, z_height = 0.036, n_pts = N_NODES).astype(np.float32)
    ctrl = np.zeros(16, dtype = np.float32)
    ctrl[2] = ctrl[10] = 0.14
    frame = scene.render_quad(ctrl, pts, header_tl = 'Test TL', header_tr = 'Test TR', success = True)
    assert frame.shape == (288, 384, 3) and frame.dtype == np.uint8 and frame.std() > 10.0


def test_mps_fused_hyperbolic_policies():
    import pytest
    from x_mlps_pytorch import is_mps_hyperbolic_available

    if not is_mps_hyperbolic_available():
        pytest.skip('MPS hyperbolic kernel not available')

    for mode in ('hyperplane', 'antipodal'):
        hk = dict(hyp_mode = mode, residual = True, use_rmsnorm = True, curvature = 0.25, use_fused_kernel = True)
        pol = KnotActorCritic(OBS_DIM, ACT_DIM, hidden = 128, arch = 'hyperbolic', hyp_kwargs = hk).to('mps')
        obs_cpu = torch.randn(32, OBS_DIM)
        act, logp, val = pol.act(obs_cpu)
        assert act.device.type == 'cpu' and act.shape == (32, ACT_DIM) and torch.isfinite(act).all()
        dist, v = pol.dist_and_value(obs_cpu.to('mps'))
        loss = dist.log_prob(act.to('mps')).mean() + dist.entropy().mean() + v.square().mean()
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in pol.parameters() if p.requires_grad)

        mgr = HierarchicalComposerPolicy(HI_OBS_DIM, len(ATOMIC_SKILLS), hidden = 128, arch = 'hyperbolic', hyp_kwargs = hk).to('mps')
        hi_cpu = torch.randn(16, HI_OBS_DIM)
        ha, lp1, v1 = mgr.act(hi_cpu)
        assert ha.device.type == 'cpu' and ha.shape == (16, HI_ACT_DIM)
        lp2, se, me, ge, v2 = mgr.evaluate_actions(hi_cpu.to('mps'), ha.to('mps'))
        assert torch.allclose(lp1, lp2.cpu(), atol = 1e-4) and torch.allclose(v1, v2.cpu(), atol = 1e-4)
        (lp2.mean() + v2.square().mean() - (se + me + ge).mean()).backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in mgr.parameters() if p.requires_grad)
