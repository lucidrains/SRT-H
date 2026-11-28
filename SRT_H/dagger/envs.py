from __future__ import annotations

from collections import deque
from contextlib import contextmanager
from typing import Any, Callable

import numpy as np
from PIL import Image, ImageDraw

# 18 corrective instructions from SRT-H (Kim et al., 2025, Supplementary Methods)

DEFAULT_CORRECTIVE_COMMANDS = [
    *(f'move {arm} arm {d}' for arm in ('left', 'right') for d in ('to the left', 'to the right', 'higher', 'lower', 'towards me', 'away from me')),
    *(f'{op} {arm} gripper' for arm in ('left', 'right') for op in ('open', 'close')),
    'open both grippers',
    'close both grippers',
]


# helpers

def exists(v) -> bool:
    return v is not None


def default(v, d):
    return v if exists(v) else d


def to_np(x) -> np.ndarray:
    if hasattr(x, 'detach'):
        return x.detach().cpu().numpy().astype(np.float32)
    return np.asarray(x, dtype = np.float32)


def flat_obs(obs) -> np.ndarray:
    if isinstance(obs, dict):
        parts = [to_np(obs[k]).reshape(-1) for k in ('observation', 'desired_goal') if k in obs]
        if parts:
            return np.concatenate(parts)
        return np.concatenate([to_np(v).reshape(-1) for v in obs.values()])
    return to_np(obs).reshape(-1)


def pad_chunk(arr: np.ndarray, length: int) -> np.ndarray:
    if len(arr) >= length:
        return arr[:length]
    return np.pad(arr, ((0, length - len(arr)), (0, 0)), mode = 'edge')


def _make_spaces(n_actions: int, obs_dim: int):
    try:
        from gymnasium import spaces
        return spaces.Discrete(n_actions), spaces.Box(-1., 1., (obs_dim,), np.float32)
    except ImportError:
        act_space = type('Discrete', (), {'n': n_actions})()
        obs_space = type('Box', (), {'shape': (obs_dim,), 'low': np.full(obs_dim, -1., np.float32), 'high': np.full(obs_dim, 1., np.float32)})()
        return act_space, obs_space


# built-in gridworld environment (works even without gymnasium installed)

class LavaGridEnv:
    """Self-contained 6x6 Lava Grid World for action-free critique (Good/Bad) or direct FlowDAgger."""

    DIRS = ((0, -1), (1, 0), (0, 1), (-1, 0))  # 0: up, 1: right, 2: down, 3: left

    MAPS = (
        ((0, 0), (5, 5), ((1, 2), (2, 2), (3, 2), (4, 2), (2, 3), (4, 4))),          # M1: Lava Wall
        ((0, 0), (5, 5), ((1, 3), (2, 2), (3, 1), (4, 2), (3, 4), (1, 1))),          # M2: Magma River
        ((0, 1), (5, 3), ((2, 1), (2, 2), (3, 2), (3, 3), (4, 1), (1, 4))),          # M3: Twin Pits
        ((0, 5), (5, 0), ((1, 4), (1, 3), (2, 2), (3, 1), (3, 2), (4, 3), (2, 4))),  # M4: Lava Gauntlet
    )

    def __init__(self, size: int = 6, max_steps: int = 24):
        self.size = size
        self.max_steps = max_steps
        self.action_space, self.observation_space = _make_spaces(4, 10)
        self.spec = type('Spec', (), {'id': 'LavaGrid-v0'})()

        self.pos = (0, 0)
        self.goal = (size - 1, size - 1)
        self.lava: set[tuple[int, int]] = set()
        self.trail: list[tuple[int, int]] = []
        self.last_dir = 1
        self.steps = 0
        self.event = ''

    def _build_map(self, seed: int | None):
        s = int(default(seed, 0))
        if s < 104:
            start, goal, lava = self.MAPS[s % len(self.MAPS)]
            return tuple(start), tuple(goal), set(lava)

        rng = np.random.default_rng(s)
        start = (0, int(rng.integers(self.size)))
        goal = (self.size - 1, int(rng.integers(self.size)))

        safe = {start, goal}
        x, y = start
        while (x, y) != goal:
            if x < goal[0] and (y == goal[1] or rng.random() < 0.55):
                x += 1
            elif y < goal[1]:
                y += 1
            elif y > goal[1]:
                y -= 1
            safe.add((x, y))

        cands = [(i, j) for i in range(self.size) for j in range(self.size) if (i, j) not in safe]
        rng.shuffle(cands)
        return start, goal, set(cands[:7])

    def _obs(self) -> np.ndarray:
        """Egocentric local obs: 4-dir hazards, 4-dir goal alignment, and relative goal vector."""
        span = self.size - 1
        x, y = self.pos
        gx, gy = self.goal
        d0 = abs(gx - x) + abs(gy - y)

        hazards, progress = [], []
        for dx, dy in self.DIRS:
            nx, ny = x + dx, y + dy
            oob = not (0 <= nx < self.size and 0 <= ny < self.size)
            hazards.append(1. if (oob or (nx, ny) in self.lava) else 0.)

            dn = abs(gx - nx) + abs(gy - ny) if not oob else d0 + 1
            progress.append(1. if dn < d0 else (-1. if dn > d0 else 0.))

        return np.asarray([*hazards, *progress, (gx - x) / span, (gy - y) / span], dtype = np.float32)

    def reset(self, *, seed: int | None = None, options = None):
        self.pos, self.goal, self.lava = self._build_map(seed)
        self.trail = [self.pos]
        self.last_dir = 1
        self.steps = 0
        self.event = ''
        return self._obs(), {'is_success': False}

    def step(self, action: int):
        a = int(action) % 4
        self.last_dir = a

        dx, dy = self.DIRS[a]
        nx, ny = self.pos[0] + dx, self.pos[1] + dy
        if 0 <= nx < self.size and 0 <= ny < self.size:
            self.pos = (nx, ny)

        self.trail.append(self.pos)
        self.steps += 1

        if self.pos in self.lava:
            self.event = 'lava'
            return self._obs(), -100.0, True, False, {'is_success': False, 'event': 'lava'}

        if self.pos == self.goal:
            self.event = 'goal'
            return self._obs(), 100.0, True, False, {'is_success': True, 'event': 'goal'}

        return self._obs(), -2.0, False, self.steps >= self.max_steps, {'is_success': False, 'event': ''}

    def bfs_action(self) -> int:
        queue = deque([(self.pos, None)])
        seen = {self.pos}

        while queue:
            (x, y), first = queue.popleft()
            if (x, y) == self.goal and exists(first):
                return first

            for a, (dx, dy) in enumerate(self.DIRS):
                nx, ny = x + dx, y + dy
                if 0 <= nx < self.size and 0 <= ny < self.size and (nx, ny) not in self.lava and (nx, ny) not in seen:
                    seen.add((nx, ny))
                    queue.append(((nx, ny), default(first, a)))

        return 0

    def reckless_action(self, rng) -> int:
        """Multi-modal goal-seeking prior ignoring lava (+20% random exploration)."""
        if rng.random() < 0.20:
            return int(rng.integers(4))

        dx = self.goal[0] - self.pos[0]
        dy = self.goal[1] - self.pos[1]
        cands = []
        if dx > 0: cands.append(1)
        elif dx < 0: cands.append(3)
        if dy > 0: cands.append(2)
        elif dy < 0: cands.append(0)
        return int(rng.choice(cands)) if cands else int(rng.integers(4))

    def render(self) -> np.ndarray:
        side, cell, pad = 384, 58, 18
        img = Image.new('RGB', (side, side), (10, 14, 23))
        draw = ImageDraw.Draw(img)

        def center(gx, gy):
            return pad + gx * cell + cell // 2, pad + gy * cell + cell // 2

        for gy in range(self.size):
            for gx in range(self.size):
                x0, y0 = pad + gx * cell + 3, pad + gy * cell + 3
                x1, y1 = x0 + cell - 6, y0 + cell - 6

                if (gx, gy) in self.lava:
                    draw.rounded_rectangle([x0, y0, x1, y1], radius = 10, fill = (165, 32, 20), outline = (251, 113, 60), width = 2)
                    draw.rounded_rectangle([x0 + 8, y0 + 8, x1 - 8, y1 - 8], radius = 7, fill = (234, 88, 12))
                    draw.ellipse([x0 + 16, y0 + 16, x1 - 16, y1 - 16], fill = (253, 186, 60))
                elif (gx, gy) == self.goal:
                    draw.rounded_rectangle([x0, y0, x1, y1], radius = 10, fill = (12, 62, 48), outline = (52, 211, 153), width = 2)
                    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
                    draw.polygon([(cx, cy - 16), (cx + 15, cy), (cx, cy + 16), (cx - 15, cy)], fill = (52, 211, 153), outline = (167, 243, 208))
                else:
                    draw.rounded_rectangle([x0, y0, x1, y1], radius = 10, fill = (21, 30, 46), outline = (38, 52, 76), width = 1)

        if len(self.trail) > 1:
            pts = [center(x, y) for x, y in self.trail]
            draw.line(pts, fill = (56, 189, 248), width = 4)
            for px, py in pts[:-1]:
                draw.ellipse([px - 4, py - 4, px + 4, py + 4], fill = (125, 211, 252))

        ax, ay = center(*self.pos)
        if self.event == 'lava':
            draw.ellipse([ax - 21, ay - 21, ax + 21, ay + 21], fill = (244, 63, 94), outline = (254, 205, 211), width = 3)
            draw.line([(ax - 9, ay - 9), (ax + 9, ay + 9)], fill = (255, 255, 255), width = 4)
            draw.line([(ax + 9, ay - 9), (ax - 9, ay + 9)], fill = (255, 255, 255), width = 4)
        else:
            col = (52, 211, 153) if self.event == 'goal' else (56, 189, 248)
            draw.ellipse([ax - 20, ay - 20, ax + 20, ay + 20], fill = col, outline = (240, 249, 255), width = 3)
            dx, dy = self.DIRS[self.last_dir]
            draw.ellipse([ax + dx * 10 - 4, ay + dy * 10 - 4, ax + dx * 10 + 4, ay + dy * 10 + 4], fill = (10, 14, 23))

        return np.asarray(img, dtype = np.uint8)

    def close(self):
        pass


# pluggable environment preset registry

_ENV_PRESETS: list[tuple[Callable[[Any, str], bool], Callable[[Any, str], dict[str, Any]]]] = []


def register_env_preset(match_fn: Callable[[Any, str], bool], preset_fn: Callable[[Any, str], dict[str, Any]]):
    """Register a declarative control / UI preset for any custom Gymnasium environment."""
    _ENV_PRESETS.insert(0, (match_fn, preset_fn))


def _lunar_heuristic(env, obs):
    from gymnasium.envs.box2d.lunar_lander import heuristic
    return heuristic(env.unwrapped, obs)


def _default_pos_goal(env, obs):
    raw = getattr(env, '_raw_obs', None)
    if not isinstance(raw, dict):
        return None, None
    o = raw.get('observation')
    pos = to_np(o[:3]) if (exists(o) and len(o) >= 3) else to_np(raw.get('achieved_goal', np.zeros(3)))
    goal = to_np(raw['desired_goal']) if 'desired_goal' in raw else None
    return pos, goal


def _spatial_scale(env) -> float:
    raw = getattr(env, 'env', env)
    if hasattr(raw, 'SCALING'):
        return float(0.01 * raw.SCALING)
    if hasattr(raw, 'step_scale'):
        return float(raw.step_scale)
    return 0.05


def _camera_info(env) -> dict[str, Any]:
    raw = getattr(env, 'env', env) if exists(env) else None
    vm, pm = getattr(raw, '_view_matrix', None), getattr(raw, '_proj_matrix', None)
    if exists(vm) and exists(pm):
        V = np.asarray(vm, dtype = np.float64).reshape(4, 4, order = 'F')
        P = np.asarray(pm, dtype = np.float64).reshape(4, 4, order = 'F')
        return {
            'view_proj': (P @ V).tolist(),
            'cam_right': V[0, :3].tolist(),
            'cam_up': V[1, :3].tolist(),
            'cam_fwd': (-V[2, :3]).tolist(),
        }
    return {'view_proj': None, 'cam_right': [1., 0., 0.], 'cam_up': [0., 0., 1.], 'cam_fwd': [0., 1., 0.]}


def resolve_env_preset(env) -> dict[str, Any]:
    if not exists(env):
        return {}
    eid = getattr(getattr(env, 'spec', None), 'id', '') or type(env).__name__
    for match_fn, preset_fn in _ENV_PRESETS:
        if match_fn(env, eid):
            return preset_fn(env, eid)
    return {'title': eid}


SURROL_TASKS = frozenset({
    'NeedleReach-v0', 'GauzeRetrieve-v0', 'NeedlePick-v0', 'PegTransfer-v0',
    'NeedleRegrasp-v0', 'BiPegTransfer-v0', 'ECMReach-v0', 'MisOrient-v0',
    'StaticTrack-v0', 'ActiveTrack-v0',
})


def make_env_from_id(env_or_id):
    if not isinstance(env_or_id, str):
        return env_or_id
    if env_or_id.startswith('LavaGrid'):
        return LavaGridEnv()
    if env_or_id in SURROL_TASKS:
        from laparoscopic_env import make_env
        env = make_env(env_or_id, render = False, camera = True, goal_in_state = True)
        env.spec = type('Spec', (), {'id': env_or_id})()
        return env
    import gymnasium as gym
    return gym.make(env_or_id, render_mode = 'rgb_array')


# built-in presets

register_env_preset(
    lambda e, eid: eid.startswith('Pendulum'),
    lambda e, eid: {
        'title': eid,
        'action_names': ['torque'],
        'spatial_mode': 'none',
        'pad_mode': 'axes',
        'pad_axes': [{'dim': 0, 'scale': 1., 'neg': '← CCW', 'pos': 'CW →'}, None, None],
        'success_reward': -250.,
        'takeover_fps': 22,
    },
)

register_env_preset(
    lambda e, eid: eid.startswith('CartPole'),
    lambda e, eid: {
        'title': eid,
        'action_names': ['push_left', 'push_right'],
        'spatial_mode': 'none',
        'pad_mode': 'discrete',
        'discrete_pad': {'center': 0, 'left': 0, 'right': 1, 'up': 1, 'down': 0},
        'success_reward': 195.,
        'takeover_fps': 22,
    },
)

register_env_preset(
    lambda e, eid: eid.startswith('LunarLander') and not eid.startswith('LunarLanderContinuous'),
    lambda e, eid: {
        'title': eid,
        'action_names': ['noop', 'left', 'main', 'right'],
        'spatial_mode': '2d_state',
        'pad_mode': 'discrete',
        'discrete_pad': {'center': 0, 'left': 1, 'up': 2, 'right': 3, 'down': 0},
        'neutral_action': 0,
        'success_reward': 180.,
        'takeover_fps': 22,
        'pos_fn': lambda env, o: (to_np(o[:2]), np.array([0., 0.], dtype = np.float32)),
        'oracle_fn': lambda env, o: int(_lunar_heuristic(env, o)),
    },
)

register_env_preset(
    lambda e, eid: eid.startswith('LunarLanderContinuous'),
    lambda e, eid: {
        'title': eid,
        'action_names': ['main_thrust', 'side_thrust'],
        'spatial_mode': '2d_state',
        'pad_mode': 'axes',
        'pad_axes': [
            {'dim': 1, 'scale': 1., 'neg': '← Left', 'pos': 'Right →'},
            {'dim': 0, 'scale': 1., 'neg': '↓ Coast', 'pos': '↑ Main'},
            None,
        ],
        'neutral_action': [-1., 0.],
        'success_reward': 180.,
        'takeover_fps': 22,
        'pos_fn': lambda env, o: (to_np(o[:2]), np.array([0., 0.], dtype = np.float32)),
        'oracle_fn': lambda env, o: np.asarray(_lunar_heuristic(env, o), dtype = np.float32),
    },
)

register_env_preset(
    lambda e, eid: 'SurRoL' in type(e).__name__ or hasattr(e, 'oracle_action'),
    lambda e, eid: {
        'title': f'SRT-H · {eid}',
        'action_names': ['dx', 'dy', 'dz', 'dyaw', 'jaw'] if getattr(getattr(e, 'action_space', None), 'shape', ()) == (5,) else None,
        'default_chunk': 8,
        'spatial_mode': '3d_delta',
        'pad_mode': 'camera_3d',
        'corrective_commands': DEFAULT_CORRECTIVE_COMMANDS,
        'oracle_fn': (lambda env, o: env.oracle_action()) if hasattr(e, 'oracle_action') else None,
    },
)

register_env_preset(
    lambda e, eid: eid.startswith('LavaGrid'),
    lambda e, eid: {
        'title': 'Lava Grid',
        'action_names': ['up', 'right', 'down', 'left'],
        'spatial_mode': 'none',
        'pad_mode': 'discrete',
        'discrete_pad': {'center': 1, 'up': 0, 'right': 1, 'down': 2, 'left': 3},
        'neutral_action': 1,
        'takeover_fps': 5,
        'playback_fps': 3,
        'default_feedback': 'critique',
        'default_chunk': 1,
        'flow_steps': 5,
        'oracle_fn': lambda env, o: env.bfs_action(),
        'pretrain_fn': lambda env, o, rng: env.reckless_action(rng),
    },
)


# environment-agnostic adapter

class EnvAdapter:
    """Environment-agnostic adapter decoupling Gym / SurRoL / custom envs from ML training and UI."""

    def __init__(
        self,
        env = None,
        *,
        title: str | None = None,
        action_dim: int | None = None,
        action_chunk_len: int | None = None,
        action_names: list[str] | None = None,
        action_bounds: tuple[float, float] = (-1., 1.),
        spatial_dims: tuple[int, ...] | None = None,
        spatial_mode: str | None = None,
        pad_mode: str | None = None,
        pad_axes: list[dict | None] | None = None,
        discrete_pad: dict[str, int] | None = None,
        neutral_action: Any = None,
        gripper_dim: int | None = None,
        corrective_commands: list[str] | None = None,
        pos_fn: Callable[[Any, Any], tuple[np.ndarray | None, np.ndarray | None]] | None = None,
        oracle_fn: Callable[[Any, Any], Any] | None = None,
        pretrain_fn: Callable[[Any, Any, Any], Any] | None = None,
        success_fn: Callable[[float, bool, bool, dict], bool] | None = None,
        success_reward: float | None = None,
        takeover_fps: int = 12,
        playback_fps: int | None = None,
        default_feedback: str | None = None,
        camera: bool = False,
        fallback_action_dim: int | None = None,
    ):
        preset = resolve_env_preset(env)
        self.env = env
        self.camera = camera
        self.preset = preset

        self.title = title or preset.get('title') or 'FlowDAgger'
        self.takeover_fps = int(preset.get('takeover_fps', takeover_fps))
        self.playback_fps = int(default(playback_fps, preset.get('playback_fps', 22)))
        self.default_feedback = str(default_feedback or preset.get('default_feedback', 'takeover'))
        self.pos_fn = pos_fn or preset.get('pos_fn') or _default_pos_goal
        self.oracle_fn = oracle_fn or preset.get('oracle_fn')
        self.pretrain_fn = pretrain_fn or preset.get('pretrain_fn')
        self.success_reward = default(success_reward, preset.get('success_reward'))
        self.success_fn = success_fn
        self.corrective_commands = list(default(corrective_commands, preset.get('corrective_commands', [])))

        act_space = getattr(env, 'action_space', None)
        self.is_discrete = hasattr(act_space, 'n') and not hasattr(act_space, 'low')
        inferred_dim = (
            int(act_space.n) if self.is_discrete
            else int(act_space.shape[0]) if (exists(act_space) and hasattr(act_space, 'shape'))
            else fallback_action_dim
        )
        assert exists(action_dim or inferred_dim), 'pass `policy`, `env`, `trajectories`, or `action_dim`'

        self.action_dim = int(action_dim or inferred_dim)
        self.action_chunk_len = int(action_chunk_len or preset.get('default_chunk', 16))

        names = action_names or preset.get('action_names')
        self.action_names = list(names) if exists(names) else [f'a{i}' for i in range(self.action_dim)]
        assert len(self.action_names) == self.action_dim

        if not self.is_discrete and exists(act_space) and hasattr(act_space, 'low'):
            self.action_low = np.asarray(act_space.low, dtype = np.float32).reshape(-1)
            self.action_high = np.asarray(act_space.high, dtype = np.float32).reshape(-1)
        else:
            self.action_low = np.full(self.action_dim, action_bounds[0], dtype = np.float32)
            self.action_high = np.full(self.action_dim, action_bounds[1], dtype = np.float32)

        default_spatial = '3d_delta' if (not exists(env) and self.action_dim >= 3) else 'none'
        self.spatial_mode = spatial_mode or preset.get('spatial_mode') or default_spatial
        self.spatial_dims = (
            tuple(spatial_dims) if exists(spatial_dims)
            else tuple(range(min(3, self.action_dim))) if self.spatial_mode == '3d_delta'
            else ()
        )

        default_pad = 'discrete' if self.is_discrete else ('camera_3d' if self.spatial_mode == '3d_delta' else 'axes')
        self.pad_mode = pad_mode or preset.get('pad_mode') or default_pad

        custom_axes = pad_axes or preset.get('pad_axes')
        if exists(custom_axes):
            self.pad_axes = list(custom_axes)
        elif self.pad_mode == 'axes':
            self.pad_axes = [
                {'dim': i, 'scale': 1., 'neg': f'-{self.action_names[i]}', 'pos': f'+{self.action_names[i]}'} if i < self.action_dim else None
                for i in range(3)
            ]
        else:
            self.pad_axes = [None, None, None]

        self.discrete_pad = discrete_pad or preset.get('discrete_pad') or {
            'center': 0,
            'left': min(1, self.action_dim - 1),
            'up': min(2, self.action_dim - 1),
            'right': min(3, self.action_dim - 1),
            'down': 0,
        }

        inferred_grip = next((i for i, n in enumerate(self.action_names) if any(k in n.lower() for k in ('jaw', 'grip'))), None)
        self.gripper_dim = default(gripper_dim, inferred_grip)
        self.spatial_scale = _spatial_scale(env) if exists(env) else 0.05
        self.cam_info = _camera_info(env)

        na = default(neutral_action, preset.get('neutral_action'))
        if exists(na):
            self.neutral_action = self.encode_action(na)
        elif self.is_discrete:
            self.neutral_action = self.encode_action(0)
        else:
            self.neutral_action = np.clip(np.zeros(self.action_dim, dtype = np.float32), self.action_low, self.action_high)

    @contextmanager
    def headless(self):
        """Temporarily disable expensive env camera rendering during fast replay / eval."""
        orig_cam = getattr(self.env, 'camera', None) if exists(self.env) else None
        if exists(orig_cam):
            self.env.camera = False
        try:
            yield
        finally:
            if exists(orig_cam):
                self.env.camera = orig_cam

    def encode_action(self, action) -> np.ndarray:
        if not self.is_discrete:
            return np.clip(to_np(action).reshape(-1), self.action_low, self.action_high)

        is_scalar = isinstance(action, (int, np.integer)) or (isinstance(action, np.ndarray) and action.ndim == 0)
        idx = int(action) if is_scalar else int(np.argmax(to_np(action).reshape(-1)))

        vec = np.full(self.action_dim, -1., dtype = np.float32)
        vec[idx] = 1.
        return vec

    def decode_action(self, vec: np.ndarray):
        if self.is_discrete:
            return int(np.argmax(vec))
        return np.clip(vec, self.action_low, self.action_high).astype(np.float32)

    def step_env(self, action_vec: np.ndarray):
        obs, r, term, trunc, info = self.env.step(self.decode_action(action_vec))
        pos, goal = self.pos_fn(self.env, obs)
        return obs, float(r), bool(term), bool(trunc), info, pos, goal

    def is_success(self, total_reward: float, terminated: bool, truncated: bool, info: dict) -> bool:
        if exists(self.success_fn):
            return bool(self.success_fn(total_reward, terminated, truncated, info))
        if 'is_success' in info:
            return bool(info['is_success'])
        if exists(self.success_reward):
            return bool(total_reward >= self.success_reward)
        return bool(terminated and total_reward > 0)

    def raw_frame(self):
        if not exists(self.env):
            return None
        frame = self.env.latest_frame() if hasattr(self.env, 'latest_frame') else None
        if not exists(frame) and hasattr(self.env, 'render') and getattr(self.env, 'camera', True):
            try:
                frame = self.env.render()
            except Exception:
                frame = None
        return frame

    def refresh_camera(self):
        self.cam_info = _camera_info(self.env)

    def video_tensor(self):
        if self.camera and exists(self.env) and hasattr(self.env, 'video'):
            return self.env.video()
        return None

    def ui_spec(self) -> dict[str, Any]:
        """Declarative environment metadata consumed by any frontend."""
        return {
            'title': self.title,
            'is_discrete': self.is_discrete,
            'action_dim': self.action_dim,
            'action_chunk_len': self.action_chunk_len,
            'action_names': self.action_names,
            'action_low': self.action_low.tolist(),
            'action_high': self.action_high.tolist(),
            'spatial_dims': list(self.spatial_dims),
            'spatial_mode': self.spatial_mode,
            'spatial_scale': self.spatial_scale,
            'pad_mode': self.pad_mode,
            'pad_axes': self.pad_axes,
            'discrete_pad': self.discrete_pad,
            'neutral_action': self.neutral_action.tolist(),
            'gripper_dim': self.gripper_dim,
            'takeover_fps': self.takeover_fps,
            'playback_fps': self.playback_fps,
            'default_feedback': self.default_feedback,
            'has_env': exists(self.env),
            'has_oracle': exists(self.env) and exists(self.oracle_fn),
            'corrective_commands': self.corrective_commands,
            'camera': self.cam_info,
        }
