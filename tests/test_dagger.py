import json
import threading
import urllib.request

import numpy as np
import pytest
import torch

from SRT_H import ACT, FlowDAgger
from SRT_H.dagger import make_dagger_server

param = pytest.mark.parametrize


def _small_act(dim=32, dim_joint=10, dim_action=5, chunk=8, **kwargs):
    return ACT(
        dim=dim,
        dim_joint_state=dim_joint,
        dim_action=dim_action,
        action_chunk_len=chunk,
        flow_policy=True,
        xm_candidates=1,
        image_model=torch.nn.Identity(),
        heads=2,
        encoder_depth=1,
        decoder_depth=1,
        **kwargs,
    )


@param('use_freq_aware_fm', (False, True))
@param('with_norm', (False, True))
def test_act_flow_dagger_methods(use_freq_aware_fm, with_norm):
    torch.manual_seed(0)
    stats = torch.stack([torch.zeros(5), torch.ones(5) * 0.5]) if with_norm else None
    act = _small_act(use_freq_aware_fm=use_freq_aware_fm, action_norm_stats=stats)
    act.attach_steering_net(dim_hidden=32, depth=1)

    states = torch.randn(2, 4, 32)
    joints = torch.randn(2, 10)
    actions = torch.randn(2, 8, 5)

    # sampling with/without steering and returning noise
    base_a, base_w = act(state_tokens=states, joint_state=joints, return_noise=True, use_steering=False, flow_steps=4)
    steer_a, steer_w = act(state_tokens=states, joint_state=joints, return_noise=True, use_steering=True, flow_steps=4)
    assert base_a.shape == (2, 8, 5) and steer_a.shape == (2, 8, 5)
    assert base_w.shape == steer_w.shape

    # inversion + reconstruction
    w_star, recon = act.action_to_noise_latents(actions, steps=4, return_recon=True, state_tokens=states, joint_state=joints)
    assert w_star.shape == base_w.shape
    assert recon.shape == actions.shape

    # steering_loss only updates steering_net (base frozen)
    act.zero_grad()
    loss = act.steering_loss(actions, steps=4, state_tokens=states, joint_state=joints)
    loss.backward()

    steering_params = set(act.decoder_wrapper.steering_net.parameters())
    assert all(p.grad is not None for p in steering_params)
    assert all(p.grad is None for p in act.parameters() if p not in steering_params)

    # pre-inverted noise targets path
    act.zero_grad()
    loss2 = act.steering_loss(noise_targets=w_star, state_tokens=states, joint_state=joints)
    loss2.backward()
    assert torch.allclose(loss, loss2, atol=1e-5)


def test_flow_dagger_loop_freezes_base_and_steers():
    from laparoscopic_env import MockSurRoLEnv, SurRoLGymnasium

    torch.manual_seed(0)
    env = SurRoLGymnasium(MockSurRoLEnv(seed=0), max_steps=16, camera=True, goal_in_state=True)
    act = _small_act(dim=32, dim_joint=env.joint_dim, dim_action=5, chunk=8)
    act.attach_steering_net(dim_hidden=64, depth=2)

    base_snapshot = {k: v.detach().clone() for k, v in act.named_parameters() if 'steering_net' not in k}

    dagger = FlowDAgger(act, env, action_names=['dx', 'dy', 'dz', 'dyaw', 'jaw'], flow_steps=4, lr=3e-3)
    t0 = dagger.rollout(use_steering=False, seed=0)
    t1 = dagger.rollout(use_steering=False, seed=1)
    dagger.accept_autonomous(t1.id)
    assert len(t0.frames) > 0 and len(dagger.autonomous) > 0

    target = np.clip(t0.chunks[0].base_actions + 0.4, -1., 1.).astype(np.float32)
    res = dagger.preview(t0.id, 0, target, resimulate=True)
    assert res['inversion']['recon_mse'] is not None

    commit = dagger.commit_correction(t0.id, 0, target, label='move right arm higher')
    assert commit['num_interventions'] == 1

    before_err = float(np.mean((dagger._steered(t0.chunks[0]) - target) ** 2))
    out = dagger.adapt(steps=80, batch_size=8)
    after_err = float(np.mean((dagger._steered(t0.chunks[0]) - target) ** 2))

    assert out['losses'][-1] < out['losses'][0]
    assert after_err < before_err

    # base weights are 100% untouched
    for k, prev in base_snapshot.items():
        assert torch.equal(prev, dict(act.named_parameters())[k])


def test_flow_dagger_offline_arbitrary_dim_and_save(tmp_path):
    torch.manual_seed(0)
    act20 = _small_act(dim=32, dim_joint=17, dim_action=20, chunk=10)
    traj_data = {
        'name': 'dvrk_cholecystectomy_0',
        'actions': np.random.uniform(-0.5, 0.5, (25, 20)).astype(np.float32),
        'joint_states': np.random.randn(25, 17).astype(np.float32),
        'frames': [np.zeros((32, 32, 3), dtype=np.uint8) for _ in range(5)],
    }

    dagger = FlowDAgger(act20, trajectories=[traj_data], flow_steps=4)
    assert dagger.action_dim == 20 and len(dagger.trajectories) == 1

    edited = dagger.trajectories[0].chunks[0].base_actions.copy()
    edited[:, 0] = 0.7
    dagger.commit_correction(0, 0, edited, label='move left arm to the right')
    dagger.adapt(steps=10, batch_size=4)

    pt_path = dagger.save(tmp_path / 'out.pt')
    json_path = dagger.save(tmp_path / 'out.json')
    loaded_pt = torch.load(pt_path, weights_only=False)
    loaded_json = json.loads(open(json_path).read())

    assert len(loaded_pt['interventions']) == 1
    assert loaded_pt['steering_state_dict'] is not None
    assert loaded_json['interventions'][0]['label'] == 'move left arm to the right'


def test_dagger_http_gui_endpoints(tmp_path):
    from laparoscopic_env import MockSurRoLEnv, SurRoLGymnasium

    env = SurRoLGymnasium(MockSurRoLEnv(seed=0), max_steps=16, camera=True, goal_in_state=True)
    act = _small_act(dim=32, dim_joint=env.joint_dim, dim_action=5, chunk=8)
    dagger = FlowDAgger(act, env, action_names=['dx', 'dy', 'dz', 'dyaw', 'jaw'], flow_steps=4, save_path=str(tmp_path / 's.pt'))
    dagger.rollout(use_steering=False, seed=0)

    server = make_dagger_server(dagger, host='127.0.0.1', port=0)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    def req(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        r = urllib.request.Request(f'http://127.0.0.1:{port}{path}', data=data, headers={'Content-Type': 'application/json'} if data else {})
        with urllib.request.urlopen(r) as resp:
            return resp.status, resp.read()

    try:
        code, html = req('/')
        assert code == 200 and b'FlowDAgger' in html

        code, state_b = req('/api/state')
        state = json.loads(state_b)
        assert code == 200 and state['is_flow_dagger'] and state['has_oracle'] and 'camera' in state and len(state['trajectories']) == 1

        code, jpg = req('/api/traj/0/frame/0')
        assert code == 200 and jpg[:2] == b'\xff\xd8'

        code, oa_b = req('/api/oracle', {'traj_id': 0, 'chunk_idx': 0})
        oa = json.loads(oa_b)['oracle_actions']
        assert code == 200 and len(oa) == 8 and len(oa[0]) == 5

        traj = json.loads(req('/api/traj/0')[1])
        edited = traj['chunks'][0]['base_actions']
        edited[0][0] = 0.8

        code, prev_b = req('/api/preview', {'traj_id': 0, 'chunk_idx': 0, 'edited_actions': edited, 'resimulate': True})
        assert code == 200 and json.loads(prev_b)['inversion']['recon_mse'] is not None

        code, com_b = req('/api/commit', {'traj_id': 0, 'chunk_idx': 0, 'edited_actions': edited, 'label': 'close right gripper'})
        assert code == 200 and json.loads(com_b)['num_interventions'] == 1

        code, ad_b = req('/api/adapt', {'steps': 15, 'evaluate': True, 'rollout_next': True})
        ad = json.loads(ad_b)
        assert code == 200 and len(ad['losses']) == 15
        assert 'eval' in ad and 'base_eval' in ad and 'delta_reward' in ad and 'next_trajectory' in ad

        code, roll_b = req('/api/rollout', {'use_steering': True, 'seed': 0})
        assert code == 200 and json.loads(roll_b)['trajectory']['mode'] == 'steered'

        code, sv_b = req('/api/save', {})
        assert code == 200 and (tmp_path / 's.pt').exists()

        # Live interactive takeover HTTP flow (exact-step start, binary JPEG + X-State, finish, discard)
        code, st_b = req('/api/takeover/start', {'traj_id': 0, 'step': 3})
        assert code == 200 and json.loads(st_b)['step'] == 3

        code, ljpg = req('/api/live/frame')
        assert code == 200 and ljpg[:2] == b'\xff\xd8'

        for _ in range(4):
            r = urllib.request.Request(
                f'http://127.0.0.1:{port}/api/takeover/step',
                data=json.dumps({'action': [0.5, 0.0, 0.0, 0.0, -1.0]}).encode(),
                headers={'Content-Type': 'application/json', 'Accept': 'image/jpeg'},
            )
            with urllib.request.urlopen(r) as resp:
                bjpg = resp.read()
                xst = json.loads(resp.headers['X-State'])
                assert resp.status == 200 and bjpg[:2] == b'\xff\xd8' and xst['step'] >= 4

        code, fn_b = req('/api/takeover/finish', {'hand_back': True})
        fn = json.loads(fn_b)
        assert code == 200 and fn['trajectory']['mode'] == 'takeover' and fn['num_interventions'] >= 2

        before_disc = fn['num_interventions']
        code, dc_b = req('/api/discard', {'traj_id': fn['trajectory']['id']})
        dc = json.loads(dc_b)
        assert code == 200 and dc['removed'] >= 1 and dc['num_interventions'] == before_disc - dc['removed']
    finally:
        server.shutdown()
        server.server_close()


def test_flow_dagger_discrete_env():
    from gymnasium import spaces

    class TinyDiscreteEnv:
        action_space = spaces.Discrete(4)
        observation_space = spaces.Box(-1., 1., (6,), np.float32)

        def reset(self, seed=None):
            self.t = 0
            return np.zeros(6, np.float32), {}

        def step(self, action):
            assert isinstance(action, (int, np.integer)) and 0 <= action < 4
            self.t += 1
            return np.full(6, self.t * 0.1, np.float32), float(action == 2), self.t >= 10, False, {}

    dagger = FlowDAgger.from_env(TinyDiscreteEnv(), chunk=4, dim=32, heads=2, depth=1, init_rollouts=1)
    assert dagger.is_discrete and dagger.action_dim == 4 and dagger.pad_mode == 'discrete'

    dagger.start_takeover(0, 0)
    for _ in range(4):
        dagger.step_takeover(2)
    res = dagger.finish_takeover(hand_back=True)
    assert res['num_interventions'] >= 1
    out = dagger.adapt(steps=15, batch_size=4)
    assert len(out['losses']) == 15


def test_flow_dagger_lunar_lander_continuous():
    pytest.importorskip('Box2D')
    dagger = FlowDAgger.from_env(
        'LunarLanderContinuous-v3', chunk=8, dim=32, heads=2, depth=1,
        pretrain_demos=2, pretrain_steps=15, init_rollouts=1, seed=0,
    )
    assert dagger.spatial_mode == '2d_state' and dagger.pad_mode == 'axes'
    assert dagger.action_names == ['main_thrust', 'side_thrust']
    assert len(dagger.trajectories[0].frames) > 0

    oa = dagger.oracle_chunk(0, 0)
    assert oa.shape == (8, 2)
    dagger.commit_correction(0, 0, oa, label='stabilize descent')
    out = dagger.adapt(steps=20, batch_size=4)
    assert len(out['losses']) == 20
    t_steer = dagger.rollout(use_steering=True, seed=100)
    assert t_steer.mode == 'steered' and len(t_steer.frames) > 0
    dagger.env.close()


def test_flow_dagger_lava_grid_binary_critique():
    dagger = FlowDAgger.from_env(
        'LavaGrid-v0', dim=32, heads=2, depth=1,
        pretrain_demos=10, pretrain_steps=40, init_rollouts=2, seed=0,
    )
    assert dagger.is_discrete and dagger.action_chunk_len == 1 and dagger.default_feedback == 'critique'
    assert len(dagger.trajectories[0].frames) > 0 and len(dagger.eval_history) == 1

    # Pure action-free Good/Bad critiques (zero actions given!)
    r_bad = dagger.critique(0, len(dagger.trajectories[0].chunks) - 1, -1)
    r_good = dagger.critique(0, 0, +1)
    assert r_bad['num_bad'] >= 1 and r_good['num_critiques'] >= 1
    assert len(dagger.interventions) == 0

    out = dagger.adapt(steps=25, evaluate=True, rollout_next=True)
    assert len(out['losses']) == 25 and 'eval' in out and 'next_trajectory' in out
    assert dagger.eval_history[-1]['num_critiques'] == len(dagger.critiques)
    dagger.env.close()


def test_modular_trainer_and_custom_env_preset():
    from gymnasium import spaces
    from SRT_H import EnvAdapter, FlowDAggerTrainer, register_env_preset

    class Custom2DReachEnv:
        spec = type('Spec', (), {'id': 'Custom2DReach-v0'})()
        action_space = spaces.Box(-1., 1., (2,), np.float32)
        observation_space = spaces.Box(-2., 2., (4,), np.float32)

        def reset(self, *, seed=None, options=None):
            self.pos = np.array([-0.5, -0.5], dtype=np.float32)
            self.goal = np.array([0.5, 0.5], dtype=np.float32)
            self.t = 0
            return np.concatenate([self.pos, self.goal]), {}

        def step(self, action):
            a = np.clip(np.asarray(action, dtype=np.float32), -1., 1.)
            self.pos = self.pos + 0.1 * a
            self.t += 1
            dist = float(np.linalg.norm(self.pos - self.goal))
            done = dist < 0.15 or self.t >= 12
            return np.concatenate([self.pos, self.goal]), -dist, dist < 0.15, self.t >= 12, {'is_success': dist < 0.15}

    register_env_preset(
        lambda e, eid: eid == 'Custom2DReach-v0',
        lambda e, eid: {
            'title': 'Custom 2D Reach',
            'action_names': ['vx', 'vy'],
            'spatial_mode': '2d_state',
            'pad_mode': 'axes',
            'pad_axes': [
                {'dim': 0, 'scale': 1., 'neg': '← X', 'pos': 'X →'},
                {'dim': 1, 'scale': 1., 'neg': '↓ Y', 'pos': '↑ Y'},
                None,
            ],
            'pos_fn': lambda env, o: (o[:2].copy(), o[2:4].copy()),
        },
    )

    # Pure headless EnvAdapter + FlowDAggerTrainer (zero UI / HTTP / session dependency)
    torch.manual_seed(0)
    env = Custom2DReachEnv()
    adapter = EnvAdapter(env, action_chunk_len=4)
    spec = adapter.ui_spec()
    assert spec['title'] == 'Custom 2D Reach' and spec['action_names'] == ['vx', 'vy']
    assert spec['spatial_mode'] == '2d_state' and spec['pad_mode'] == 'axes'

    act = _small_act(dim=32, dim_joint=4, dim_action=2, chunk=4)
    trainer = FlowDAggerTrainer(act, adapter, flow_steps=4, lr=3e-3)

    obs, _ = env.reset(seed=0)
    kw = trainer.obs_kwargs(obs)
    acts, _, enc, mask = trainer.sample(kw)
    target = np.full_like(acts, 0.8)
    _, w_star, recon, mse, _ = trainer.invert_actions(target, enc, mask)
    assert w_star is not None and recon.shape == (4, 2) and mse is not None

    trainer.interventions[(0, 0)] = {
        'traj_id': 0, 'chunk_idx': 0, 'obs_kwargs': kw,
        'encoded': enc.detach().cpu(), 'mask': mask,
        'actions': torch.from_numpy(target), 'noise_target': w_star.detach().cpu(),
        'recon_mse': mse, 'label': 'direct',
    }
    losses = trainer.adapt(steps=40, batch_size=4)
    assert losses[-1] < losses[0]

    # Full session also picks up the registered preset automatically
    session = FlowDAgger.from_env(Custom2DReachEnv(), chunk=4, dim=32, heads=2, depth=1, init_rollouts=1)
    assert session.title == 'Custom 2D Reach' and session.action_names == ['vx', 'vy']
    assert session.trajectories[0].positions is not None


def test_inplace_live_episode_gating_refinement_and_revert():
    from gymnasium import spaces

    class FailingReachEnv:
        spec = type('Spec', (), {'id': 'FailingReach-v0'})()
        action_space = spaces.Box(-1., 1., (2,), np.float32)
        observation_space = spaces.Box(-2., 2., (4,), np.float32)

        def reset(self, *, seed=None, options=None):
            self.t = 0
            return np.zeros(4, np.float32), {}

        def step(self, action):
            self.t += 1
            return np.full(4, self.t * 0.05, np.float32), -1.0, False, self.t >= 12, {'is_success': False}

    torch.manual_seed(0)
    session = FlowDAgger.from_env(FailingReachEnv(), chunk=2, dim=32, heads=2, depth=1, init_rollouts=1)

    # 1. Local latent refinement keeps base model grads strictly None
    act = session.policy
    obs_kw = session.trainer.obs_kwargs(np.zeros(4, np.float32))
    target = torch.full((1, 2, 2), 0.75)
    w_ref, recon = act.action_to_noise_latents(target, steps=4, refine_steps=4, return_recon=True, **obs_kw)
    assert w_ref.shape == (1, 2, 2) and recon.shape == (1, 2, 2)
    assert all(p.grad is None for p in act.parameters())

    # 2. In-place live episode with two separate human takeovers (zero reset between spans!)
    st0 = session.start_episode(seed=5, use_steering=False)
    assert st0['step'] == 0 and st0['mode'] == 'policy'
    st1 = session.step_episode()  # autonomous
    assert st1['mode'] == 'policy' and st1['step'] == 1
    st2 = session.step_episode(action=[0.8, 0.8], label='move right arm higher')  # takeover #1
    st3 = session.step_episode(action=[0.8, 0.8], label='move right arm higher')
    assert st3['mode'] == 'human' and len(st3['spans']) == 1
    st4 = session.step_episode()  # hand back in-place to policy
    assert st4['mode'] == 'policy' and len(st4['spans']) == 1
    st5 = session.step_episode(action=[-0.5, 0.5])  # takeover #2 in same episode
    assert st5['mode'] == 'human' and len(st5['spans']) == 2

    # 3. Safety gate holds failed episode out of D_int until explicit commit
    res = session.finish_episode(hand_back=False, auto_commit='gate')
    assert not res['auto_committed'] and res['added_chunks'] == 0 and res['staged_chunks'] >= 2
    assert len(session.interventions) == 0 and res['mean_recon_mse'] is not None

    com = session.commit_trajectory(res['trajectory']['id'])
    assert com['added_chunks'] == res['staged_chunks'] and len(session.interventions) >= 2

    # 4. Adapt + 1-click safe rollback restores exact SteeringNetwork weights
    before_sd = {k: v.detach().clone() for k, v in act.decoder_wrapper.steering_net.state_dict().items()}
    session.adapt(steps=20, batch_size=4, evaluate=True)
    assert session.trainer.can_revert and len(session.eval_history) == 2

    rev = session.revert_last_adapt()
    assert rev['reverted'] and len(session.eval_history) == 1
    after_sd = act.decoder_wrapper.steering_net.state_dict()
    assert all(torch.equal(before_sd[k], after_sd[k]) for k in before_sd)


def test_default_needlereach_from_env():
    session = FlowDAgger.from_env(
        'NeedleReach-v0', dim=32, heads=2, depth=1,
        pretrain_demos=2, pretrain_steps=10, init_rollouts=1, seed=0,
    )
    assert session.action_names == ['dx', 'dy', 'dz', 'dyaw', 'jaw']
    assert session.spatial_mode == '3d_delta' and session.pad_mode == 'camera_3d'
    assert len(session.trajectories[0].frames) > 0
    session.env.close()


