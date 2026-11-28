"""Gymnasium wiring between the SRT-H ACT policy and a laparoscopic surgery
simulator.

Target simulator is SurRoL (https://github.com/med-air/SurRoL, MIT), a
PyBullet da Vinci Research Kit with ten laparoscopic tasks (NeedlePick,
PegTransfer, ...). It speaks only the legacy gym API, so SurRoLGymnasium
adapts it to Gymnasium. When SurRoL is not installed, an API-compatible
stand-in (MockSurRoLEnv) keeps everything runnable on CPU within seconds.

Training is imitation learning on the scripted oracle demonstrations each
task provides (get_oracle_action) - there is no reinforcement learning here.
# The hierarchical SRT composition is not wired yet (SRT_H.SRT is a stub):
# ACT is used directly, with flow policy and explorative modeling (XM).

Setup and run:

    uv run --extra lapgym laparoscopic_env.py train        # mock stand-in (any platform)
    ./setup_lap_gym.sh --with-surrol                       # real SurRoL simulator (patched build)
    .venv-lap-gym/bin/python laparoscopic_env.py train
    .venv-lap-gym/bin/python laparoscopic_env.py train --camera --record ./videos
"""

import importlib
import os
import time
from collections import deque

import fire
import numpy as np
import torch
import torchvision.transforms as T
from gymnasium import Env as GymnasiumEnv, spaces
from torch import nn
from vit_pytorch import ViT
from vit_pytorch.extractor import Extractor

from SRT_H.SRT_H import ACT
from SRT_H.dagger import FlowDAgger, launch_dagger_gui

TASKS = {
    'NeedleReach-v0': ('needle_reach', 'NeedleReach'),
    'GauzeRetrieve-v0': ('gauze_retrieve', 'GauzeRetrieve'),
    'NeedlePick-v0': ('needle_pick', 'NeedlePick'),
    'PegTransfer-v0': ('peg_transfer', 'PegTransfer'),
    'NeedleRegrasp-v0': ('needle_regrasp_bimanual', 'NeedleRegrasp'),
    'BiPegTransfer-v0': ('peg_transfer_bimanual', 'BiPegTransfer'),
    'ECMReach-v0': ('ecm_reach', 'ECMReach'),
    'MisOrient-v0': ('ecm_misorient', 'MisOrient'),
    'StaticTrack-v0': ('ecm_static_track', 'StaticTrack'),
    'ActiveTrack-v0': ('ecm_active_track', 'ActiveTrack'),
}


def exists(v):
    return v is not None


class MockSurRoLEnv:
    """API-compatible stand-in for the SurRoL simulator.

    Mirrors the SurRoL surface used here: spaces, reset() -> dict observation,
    step(action) -> (obs, reward, done, info), render('rgb_array') camera
    frames, and a scripted oracle. Dynamics: a point-mass tool tip chasing a
    sampled goal, like the SurRoL PSM tasks (5-dim action, sparse reward,
    dict observation). The gripper channel is inert, mirroring SurRoL's
    block_gripper mode.
    """

    action_dim = 5
    step_scale = 0.004
    distance_threshold = 0.02
    width, height = 640, 480

    def __init__(self, render_mode=None, seed=0):
        self.rng = np.random.default_rng(seed)
        self.action_space = spaces.Box(-1., 1., (self.action_dim,), np.float32)
        self.observation_space = spaces.Dict({
            'observation': spaces.Box(-np.inf, np.inf, (19,)),
            'achieved_goal': spaces.Box(-np.inf, np.inf, (3,)),
            'desired_goal': spaces.Box(-np.inf, np.inf, (3,)),
        })
        self.reset()

    def seed(self, seed):
        self.rng = np.random.default_rng(seed)
        return [seed]

    def _obs(self):
        robot_state = np.concatenate([self._tip, np.zeros(3), np.zeros(1)])
        needle_pos = np.array([0.53, 0., 0.71])
        observation = np.concatenate([
            robot_state,
            needle_pos,
            needle_pos - self._tip,
            needle_pos + np.array([0.02, 0., 0.]),
            np.zeros(3),
        ])
        return {
            'observation': observation.copy(),
            'achieved_goal': self._tip.copy(),
            'desired_goal': self._goal.copy(),
        }

    def reset(self):
        self._tip = np.array([0.48, 0.04, 0.66])
        self._goal = self.rng.uniform([0.50, -0.05, 0.675], [0.60, 0.05, 0.745])
        return self._obs()

    def step(self, action):
        action = np.clip(action, -1., 1.)
        self._tip = np.clip(self._tip + action[:3] * self.step_scale,
                            [0.45, -0.10, 0.62], [0.65, 0.10, 0.78])
        obs = self._obs()
        is_success = float(np.linalg.norm(obs['achieved_goal'] - obs['desired_goal']) < self.distance_threshold)
        return obs, is_success - 1., False, {'is_success': is_success}

    def render(self, mode='rgb_array'):
        h, w = self.height, self.width
        frame = np.zeros((h, w, 3), dtype=np.float32)
        frame += np.array([0.42, 0.27, 0.22]) * self.rng.uniform(0.88, 1.0, (h, w, 1))
        yy, xx = np.mgrid[0:h, 0:w]
        dist = np.sqrt(((xx - w / 2) / (w / 2)) ** 2 + ((yy - h / 2) / (h / 2)) ** 2)
        frame *= np.clip(1. - 0.6 * np.clip(dist - 0.55, 0., 1.) ** 1.2, 0., 1.)[..., None]
        for _ in range(5):
            cx = self.rng.integers(80, w - 80)
            cy = self.rng.integers(int(h * 0.55), h - 40)
            self._blot(frame, (cx, cy), int(self.rng.integers(18, 40)), (0.28, 0.17, 0.14))
        tip = self._project(self._tip)
        goal = self._project(self._goal)
        needle = self._project(np.array([0.53, 0., 0.71]))
        self._blot(frame, tip, 14, (0.95, 0.25, 0.2), alpha=0.35)
        self._blot(frame, goal, 10, (0.95, 0.25, 0.2), alpha=0.35)
        self._draw_line(frame, tip, (tip[0] - 150, tip[1] + 180), (0.55, 0.55, 0.58), width=8)
        self._draw_line(frame, tip, (tip[0] - 16, tip[1] - 10), (0.62, 0.62, 0.65), width=4)
        self._draw_line(frame, tip, (tip[0] - 16, tip[1] + 12), (0.62, 0.62, 0.65), width=4)
        self._draw_arc(frame, needle, 16, (0.92, 0.92, 0.95))
        self._blot(frame, goal, 6, (0.95, 0.2, 0.15))
        self._draw_ring(frame, goal, 8, (0.98, 0.98, 0.98))
        return (np.clip(frame, 0., 1.) * 255).astype(np.uint8)

    def _project(self, point):
        return np.array([
            (point[0] - 0.45) / 0.20 * self.width,
            (0.85 - point[2]) / 0.20 * self.height,
        ])

    def _blot(self, frame, center, radius, color, alpha=1.):
        h, w = frame.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        mask = (xx - center[0]) ** 2 + (yy - center[1]) ** 2 < radius ** 2
        frame[mask] = frame[mask] * (1 - alpha) + np.asarray(color, dtype=np.float32) * alpha

    def _draw_ring(self, frame, center, radius, color):
        h, w = frame.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w]
        dist = (xx - center[0]) ** 2 + (yy - center[1]) ** 2
        frame[(dist > (radius - 2) ** 2) & (dist < (radius + 2) ** 2)] = color

    def _draw_line(self, frame, start, end, color, width=3):
        h, w = frame.shape[:2]
        start, end = np.asarray(start, dtype=np.float32), np.asarray(end, dtype=np.float32)
        delta = end - start
        norm = np.linalg.norm(delta)
        if norm < 1e-6:
            return
        delta = delta / norm
        yy, xx = np.mgrid[0:h, 0:w]
        projection = (xx - start[0]) * delta[0] + (yy - start[1]) * delta[1]
        mask = (projection >= 0) & (projection <= norm)
        distance = np.abs((yy - start[1]) * delta[0] - (xx - start[0]) * delta[1])
        frame[mask & (distance < width / 2)] = color

    def _draw_arc(self, frame, center, radius, color):
        for t in np.linspace(-0.2, np.pi + 0.2, 28):
            self._blot(frame, center + np.array([np.cos(t), np.sin(t)]) * radius, 2.5, color)

    def get_oracle_action(self, obs):
        delta = np.clip((self._goal - obs['achieved_goal']) / 0.01, -1., 1.)
        return np.concatenate([delta, np.array([0., -1.])]).astype(np.float32)

    def close(self):
        pass


class SurRoLGymnasium(GymnasiumEnv):
    """Gymnasium adapter over the SurRoL API (legacy gym).

    Wraps the 4-tuple step into the gymnasium 5-tuple, converts legacy gym
    spaces, optionally concatenates the desired_goal into the joint state
    (goal conditioning, as in SurRoL RL), and serves camera frames as
    stacked, normalized video tensors for ACT's `video` path.
    """

    metadata = {'render_modes': ['human', 'rgb_array'], 'render_fps': 30}
    img_size = 224
    frame_stack = 4

    def __init__(self, env, *, max_steps=50, camera=False, goal_in_state=True):
        super().__init__()
        self.env = env
        self.max_steps = max_steps
        self.camera = camera
        self.goal_in_state = goal_in_state
        self.action_space = self._convert_space(env.action_space)
        self.observation_space = self._convert_space(env.observation_space)
        self._frames = deque(maxlen=self.frame_stack)
        self._camera_ok = True
        self._raw_obs = None
        self._steps = 0

    @staticmethod
    def _convert_space(space):
        if isinstance(space, spaces.Box):
            return space
        if isinstance(space, spaces.Dict):
            return spaces.Dict({k: SurRoLGymnasium._convert_space(v) for k, v in space.spaces.items()})
        if hasattr(space, 'spaces'):
            return spaces.Dict({k: SurRoLGymnasium._convert_space(v) for k, v in space.spaces.items()})
        if hasattr(space, 'low'):
            return spaces.Box(space.low, space.high, dtype=space.dtype)
        if hasattr(space, 'n'):
            return spaces.Discrete(int(space.n))
        raise TypeError(f'unsupported space {space!r}')

    def state_of(self, obs):
        state = obs['observation'] if isinstance(obs, dict) else obs
        if self.goal_in_state:
            state = np.concatenate([state, obs['desired_goal']])
        return state

    @property
    def joint_dim(self):
        obs_space = self.observation_space
        if 'observation' in obs_space.spaces:
            dim = obs_space.spaces['observation'].shape[0]
        else:
            dim = obs_space.shape[0]
        return (dim + 3) if self.goal_in_state else dim

    def _capture(self):
        if not self.camera or not self._camera_ok:
            return None
        try:
            frame = self.env.render('rgb_array')
        except Exception:
            self._camera_ok = False
            return None
        if frame is None or frame.size == 0 or float(np.std(frame)) < 1e-3:
            self._camera_ok = False
            return None
        self._frames.append(frame)
        return frame

    def latest_frame(self):
        return self._frames[-1] if self._frames else None

    @staticmethod
    def _process_frame(frame):
        transform = T.Compose([
            T.ToTensor(),
            T.Resize(SurRoLGymnasium.img_size + 32),
            T.CenterCrop(SurRoLGymnasium.img_size),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ])
        return transform(frame)

    def frames_to_video(self, frames):
        frames = [f for f in frames if exists(f)]
        if not frames:
            return None
        frames += [frames[0]] * (self.frame_stack - len(frames))
        return torch.stack([self._process_frame(f) for f in frames]).permute(1, 0, 2, 3)[None].float()

    def video(self):
        return self.frames_to_video(list(self._frames))

    def oracle_action(self):
        return self.env.get_oracle_action(self._raw_obs)

    def reset(self, seed=None, options=None):
        if seed is not None:
            self.env.seed(seed)
        obs = self.env.reset()
        self._raw_obs = obs
        self._steps = 0
        self._frames.clear()
        self._capture()
        return self.state_of(obs).astype(np.float32), {}

    def step(self, action):
        action = np.clip(np.asarray(action, dtype=np.float32).reshape(-1),
                         self.action_space.low, self.action_space.high)
        obs, reward, done, info = self.env.step(action)
        self._raw_obs = obs
        self._steps += 1
        self._capture()
        terminated = bool(info.get('is_success', done))
        truncated = bool(done and not terminated) or self._steps >= self.max_steps
        return self.state_of(obs).astype(np.float32), float(reward), terminated, truncated, dict(info)

    def close(self):
        self.env.close()


def load_simulator(task, render):
    try:
        module_name, class_name = TASKS[task]
        env_cls = getattr(importlib.import_module(f'surrol.tasks.{module_name}'), class_name)
        env = env_cls(render_mode='human' if render else None)
        try:
            import gym as legacy_gym
            max_steps = legacy_gym.spec(task).max_episode_steps
        except Exception:
            max_steps = 50
        return env, max_steps
    except ImportError:
        return MockSurRoLEnv(render_mode='human' if render else None), 50


def make_env(task, render, camera, goal_in_state):
    sim, max_steps = load_simulator(task, render)
    env = SurRoLGymnasium(sim, max_steps=max_steps, camera=camera, goal_in_state=goal_in_state)
    print(f'{type(sim).__name__} | {task} | joint dim {env.joint_dim} | action dim {env.action_space.shape[0]} | max {env.max_steps} steps')
    return env


def resolve_image_model(camera, image_model):
    if image_model == 'auto':
        image_model = 'vit' if camera else 'none'
    assert not (camera and image_model == 'none'), 'the camera path needs an image model (vit or efficientnet)'
    return image_model


def make_image_model(kind, dim):
    if kind == 'efficientnet':
        return None
    if kind == 'none':
        return nn.Identity()
    vit = ViT(image_size=224, patch_size=32, num_classes=1000, dim=dim, depth=1, heads=4, mlp_dim=dim * 2)
    return Extractor(vit, return_embeddings_only=True)


def build_act(env, *, dim=64, chunk=16, image_model='none', flow_policy=True, xm_candidates=2, heads=2, depth=1, device='cpu'):
    act = ACT(
        dim=dim,
        dim_joint_state=env.joint_dim,
        action_chunk_len=chunk,
        dim_action=env.action_space.shape[0],
        flow_policy=flow_policy,
        xm_candidates=xm_candidates,
        image_model=make_image_model(image_model, dim),
        heads=heads,
        encoder_depth=depth,
        decoder_depth=depth,
    )
    return act.to(device)


def sample(act, env, camera, device):
    joint_state = torch.from_numpy(env.state_of(env._raw_obs))[None].float().to(device)
    with torch.no_grad():
        video = env.video() if camera else None
        if exists(video):
            sampled = act(video=video.to(device), joint_state=joint_state)[0]
        else:
            sampled = act(state_tokens=torch.zeros(1, 1, act.dim, device=device), joint_state=joint_state)[0]
    return sampled.cpu().numpy()


def write_video(frames, path):
    import imageio
    imageio.mimsave(path, [f for f in frames if f is not None], fps=30)


def rollout(env, act=None, *, episodes=3, chunk=16, camera=False, device='cpu', seed=0, record=None):
    if exists(record):
        os.makedirs(record, exist_ok=True)
    returns = []
    for ep in range(episodes):
        env.reset(seed=seed + ep)
        frames = [env.latest_frame()] if record else None
        total, steps, done = 0., 0, False
        buffer, pos = None, 0
        while not done:
            if act is None:
                action = env.action_space.sample()
            else:
                if buffer is None or pos >= len(buffer):
                    buffer = sample(act, env, camera, device)
                    pos = 0
                action = buffer[pos]
                pos += 1
            _, reward, terminated, truncated, _ = env.step(action)
            if record:
                frames.append(env.latest_frame())
            total += reward
            steps += 1
            done = terminated or truncated
        if record:
            path = os.path.join(record, f'episode_{ep}.mp4')
            write_video(frames, path)
            print(f'saved {path}')
        status = 'SUCCESS' if terminated else 'timeout'
        print(f'episode {ep} | {status} | return {total:.2f} | steps {steps}')
        returns.append(total)
    return returns


def collect_demos(env, num_demos, seed=0):
    demos = []
    for ep in range(num_demos):
        obs, _ = env.reset(seed=seed + ep)
        joints, actions, frames = [], [], [env.latest_frame()]
        for _ in range(env.max_steps):
            actions.append(env.oracle_action())
            joints.append(obs)
            obs, reward, terminated, truncated, info = env.step(actions[-1])
            frames.append(env.latest_frame())
            if terminated or truncated:
                break
        demos.append((
            np.asarray(joints, dtype=np.float32),
            np.asarray(actions, dtype=np.float32),
            frames,
        ))
        print(f'demo {ep} | {len(actions)} oracle steps')
    return demos


def fit(env, demos, *, dim=64, chunk=16, image_model='none', flow_policy=True, xm_candidates=2, heads=2, depth=1,
        steps=500, batch_size=1, lr=1e-4, camera=False, device='cpu', seed=0):
    act = build_act(env, dim=dim, chunk=chunk, image_model=image_model, flow_policy=flow_policy,
                    xm_candidates=xm_candidates, heads=heads, depth=depth, device=device).train()
    print(f'ACT policy: {sum(p.numel() for p in act.parameters()) / 1e6:.2f}M params')
    optimizer = torch.optim.AdamW(act.parameters(), lr=lr)
    rng = np.random.default_rng(seed)
    for it in range(steps):
        js, ac, vids = [], [], []
        for _ in range(batch_size):
            joints, actions, frames = demos[rng.integers(len(demos))]
            start = rng.integers(len(actions))
            js.append(joints[start])
            ac.append(np.pad(actions[start:start + chunk], ((0, max(0, start + chunk - len(actions))), (0, 0)), mode='edge'))
            if camera:
                v = env.frames_to_video(frames[max(0, start + 1 - env.frame_stack): start + 1])
                if exists(v):
                    vids.append(v)
        kwargs = {
            'joint_state': torch.from_numpy(np.asarray(js, dtype=np.float32)).to(device),
            'actions': torch.from_numpy(np.asarray(ac, dtype=np.float32)).to(device),
        }
        if len(vids) == batch_size:
            kwargs['video'] = torch.cat(vids, dim=0).to(device)
        else:
            kwargs['state_tokens'] = torch.zeros(batch_size, 1, act.dim, device=device)
        loss = act(**kwargs)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if it % 50 == 0 or it == steps - 1:
            print(f'iter {it:4d} | loss {loss.item():.4f}')
    return act


def train(
    *,
    task='NeedlePick-v0',
    demos=10,
    train_steps=500,
    chunk=16,
    dim=64,
    heads=2,
    depth=1,
    lr=1e-4,
    camera=False,
    goal=True,
    image_model='auto',
    flow_policy=False,
    render=False,
    device='cpu',
    seed=0,
    episodes=3,
    record=None,
):
    """Imitation-learn the ACT policy on scripted oracle demonstrations, then evaluate it."""
    if exists(record):
        camera = True
        print(f'recording episodes to {record} (camera enabled)')
    env = make_env(task, render, camera, goal)
    started = time.time()
    print('collecting oracle demonstrations...')
    collected = collect_demos(env, num_demos=demos, seed=seed)
    act = fit(env, collected, dim=dim, chunk=chunk, image_model=resolve_image_model(camera, image_model),
              flow_policy=flow_policy, heads=heads, depth=depth, steps=train_steps, lr=lr,
              camera=camera, device=device, seed=seed)
    act.eval()
    print('evaluating the trained policy...')
    rollout(env, act, episodes=episodes, chunk=chunk, camera=camera, device=device, seed=seed, record=record)
    print(f'done in {time.time() - started:.1f}s')
    env.close()


def evaluate(
    *,
    task='NeedlePick-v0',
    policy='act',
    episodes=3,
    chunk=16,
    dim=64,
    heads=2,
    depth=1,
    camera=False,
    goal=True,
    image_model='auto',
    flow_policy=False,
    render=False,
    device='cpu',
    seed=0,
    record=None,
):
    """Roll out ACT (or a random policy) against the simulator."""
    if exists(record):
        camera = True
        print(f'recording episodes to {record} (camera enabled)')
    env = make_env(task, render, camera, goal)
    started = time.time()
    act = None
    if policy == 'act':
        act = build_act(env, dim=dim, chunk=chunk, image_model=resolve_image_model(camera, image_model),
                        flow_policy=flow_policy, heads=heads, depth=depth, device=device).eval()
        print(f'ACT policy: {sum(p.numel() for p in act.parameters()) / 1e6:.2f}M params')
    rollout(env, act, episodes=episodes, chunk=chunk, camera=camera, device=device, seed=seed, record=record)
    print(f'done in {time.time() - started:.1f}s')
    env.close()


def dagger(
    *,
    task='NeedleReach-v0',
    demos=12,
    train_steps=300,
    batch_size=16,
    chunk=8,
    dim=64,
    heads=4,
    depth=2,
    lr=1e-3,
    init_rollouts=5,
    host='127.0.0.1',
    port=7860,
    device='cpu',
    seed=0,
    open_browser=False,
):
    """Train a base Flow-ACT policy on SurRoL demos and launch the FlowDAgger correction GUI."""
    torch.manual_seed(seed)
    env = make_env(task, render=False, camera=True, goal_in_state=True)
    print(f'collecting {demos} oracle demos for base policy...')
    env.camera = False
    collected = collect_demos(env, num_demos=demos, seed=seed)
    act = fit(env, collected, dim=dim, chunk=chunk, image_model='none', flow_policy=True,
              xm_candidates=1, heads=heads, depth=depth, steps=train_steps, batch_size=batch_size, lr=lr,
              camera=False, device=device, seed=seed).eval()
    act.attach_steering_net(dim_hidden=128)
    env.camera = True
    action_names = ['dx', 'dy', 'dz', 'dyaw', 'jaw'] if env.action_space.shape[0] == 5 else None
    session = FlowDAgger(act, env, action_names=action_names, camera=False, device=device)
    for i in range(init_rollouts):
        t = session.rollout(use_steering=False, seed=seed + 100 + i)
        print(f'initial {t.name} | {"SUCCESS" if t.success else "miss"} | {t.steps} steps')
    session.record_baseline_eval()
    try:
        launch_dagger_gui(session, host=host, port=port, open_browser=open_browser)
    finally:
        env.close()


if __name__ == '__main__':
    fire.Fire({'train': train, 'evaluate': evaluate, 'dagger': dagger})
