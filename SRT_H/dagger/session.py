from __future__ import annotations

import io
import threading
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch
from PIL import Image

from SRT_H.SRT_H import ACT
from SRT_H.dagger.envs import (
    EnvAdapter,
    default,
    exists,
    flat_obs,
    make_env_from_id,
    pad_chunk,
    resolve_env_preset,
    to_np,
)
from SRT_H.dagger.trainer import FlowDAggerTrainer


def encode_jpeg(frame: np.ndarray | bytes, quality: int = 64) -> bytes:
    if isinstance(frame, bytes):
        return frame
    arr = np.asarray(frame)
    if arr.dtype != np.uint8:
        arr = np.clip(arr * (255. if arr.max() <= 1. else 1.), 0, 255).astype(np.uint8)
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format = 'JPEG', quality = quality)
    return buf.getvalue()


def _summarize_eval(per_seed: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        'mean_reward': float(np.mean([p['reward'] for p in per_seed])),
        'success_rate': float(np.mean([float(p['success']) for p in per_seed])),
        'per_seed': per_seed,
    }


@dataclass
class ChunkRecord:
    start: int
    obs_kwargs: dict[str, Any]
    base_actions: np.ndarray
    edited_actions: np.ndarray
    noise: torch.Tensor | None = None
    encoded: torch.Tensor | None = None
    mask: torch.Tensor | None = None
    inverted_noise: torch.Tensor | None = None
    recon_actions: np.ndarray | None = None
    steered_actions: np.ndarray | None = None
    recon_mse: float | None = None
    noise_norm: float | None = None
    committed: bool = False
    is_takeover: bool = False
    critique: int = 0
    label: str = ''

    def clone(self, *, start: int | None = None, edited_actions: np.ndarray | None = None) -> ChunkRecord:
        return replace(
            self,
            start = default(start, self.start),
            base_actions = self.base_actions.copy(),
            edited_actions = edited_actions.copy() if exists(edited_actions) else self.edited_actions.copy(),
        )

    def to_dict(self, index: int) -> dict[str, Any]:
        return {
            'index': index,
            'start': self.start,
            'base_actions': self.base_actions.tolist(),
            'edited_actions': self.edited_actions.tolist(),
            'recon_actions': self.recon_actions.tolist() if exists(self.recon_actions) else None,
            'steered_actions': self.steered_actions.tolist() if exists(self.steered_actions) else None,
            'recon_mse': self.recon_mse,
            'noise_norm': self.noise_norm,
            'committed': self.committed,
            'is_takeover': self.is_takeover,
            'critique': self.critique,
            'label': self.label,
        }


@dataclass
class Trajectory:
    id: int
    name: str
    mode: str
    seed: int | None
    chunks: list[ChunkRecord]
    frames: list[Any] = field(default_factory = list)
    positions: np.ndarray | None = None
    goal: np.ndarray | None = None
    success: bool = False
    total_reward: float = 0.0
    steps: int = 0
    anchored: bool = False

    def frame_jpeg(self, idx: int) -> bytes:
        idx = max(0, min(idx, len(self.frames) - 1))
        if not isinstance(self.frames[idx], bytes):
            self.frames[idx] = encode_jpeg(self.frames[idx], quality = 66)
        return self.frames[idx]

    def summary(self) -> dict[str, Any]:
        mses = [c.recon_mse for c in self.chunks if exists(c.recon_mse)]
        norms = [c.noise_norm for c in self.chunks if exists(c.noise_norm)]
        return {
            'id': self.id,
            'name': self.name,
            'mode': self.mode,
            'seed': self.seed,
            'success': self.success,
            'total_reward': self.total_reward,
            'steps': self.steps,
            'anchored': self.anchored,
            'num_frames': len(self.frames),
            'num_committed': sum(c.committed for c in self.chunks),
            'num_staged': sum(c.is_takeover and not c.committed for c in self.chunks),
            'mean_recon_mse': float(np.mean(mses)) if mses else None,
            'mean_noise_norm': float(np.mean(norms)) if norms else None,
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.summary(),
            'positions': self.positions.tolist() if exists(self.positions) else None,
            'goal': self.goal.tolist() if exists(self.goal) else None,
            'chunks': [c.to_dict(i) for i, c in enumerate(self.chunks)],
        }


@dataclass
class HumanSegment:
    """One contiguous human takeover interval inside a live episode."""

    start_step: int
    end_step: int = 0
    obs: list[dict[str, Any]] = field(default_factory = list)
    actions: list[np.ndarray] = field(default_factory = list)
    starts: list[int] = field(default_factory = list)
    labels: list[str] = field(default_factory = list)

    def num_chunks(self, chunk_len: int) -> int:
        return (len(self.actions) + chunk_len - 1) // chunk_len

    def span(self, *, cur_step: int | None = None, live: bool = False) -> dict[str, Any]:
        end = max(self.start_step + 1, cur_step) if (live and exists(cur_step)) else self.end_step
        dur = (cur_step - self.start_step) if (live and exists(cur_step)) else (self.end_step - self.start_step)
        return {'start': self.start_step, 'end': end, 'dur': dur, 'live': live}


@dataclass
class LiveEpisode:
    """State of an active in-place live episode supporting seamless multi-takeover."""

    seed: int | None
    use_steering: bool
    obs: Any
    goal: np.ndarray | None
    positions: list[np.ndarray]
    frames: list[Any]
    chunks: list[ChunkRecord]
    frame: bytes
    source_reward: float | None = None
    total_reward: float = 0.0
    steps: int = 0
    done: bool = False
    success: bool = False
    frame_ver: int = 0
    human_segments: list[HumanSegment] = field(default_factory = list)
    active_human: HumanSegment | None = None
    policy_buf: np.ndarray | None = None
    policy_pos: int = 0

    def close_human(self):
        if exists(self.active_human) and self.active_human.actions:
            self.active_human.end_step = self.steps
            self.human_segments.append(self.active_human)
        self.active_human = None

    def spans(self) -> list[dict[str, Any]]:
        out = [seg.span() for seg in self.human_segments]
        if exists(self.active_human):
            out.append(self.active_human.span(cur_step = self.steps, live = True))
        return out

    def human_chunk_count(self, chunk_len: int) -> int:
        total = sum(seg.num_chunks(chunk_len) for seg in self.human_segments)
        if exists(self.active_human):
            total += self.active_human.num_chunks(chunk_len)
        return total

    def record_step(self, adapter: EnvAdapter, action_vec: np.ndarray, *, encode_frame: bool):
        obs, r, term, trunc, info, pos, goal = adapter.step_env(action_vec)
        self.obs = obs
        self.total_reward += r
        self.steps += 1
        if exists(pos):
            self.positions.append(pos)
        if exists(goal):
            self.goal = goal

        if exists(raw := adapter.raw_frame()):
            if encode_frame:
                jpg = encode_jpeg(raw, quality = 62)
                self.frames.append(jpg)
                self.frame = jpg
                self.frame_ver += 1
            else:
                self.frames.append(raw)

        self.done = term or trunc
        if self.done:
            self.success = adapter.is_success(self.total_reward, term, trunc, info)

    def telemetry(self, mode: str, chunk_len: int) -> dict[str, Any]:
        return {
            'step': self.steps,
            'seed': self.seed,
            'total_reward': self.total_reward,
            'done': self.done,
            'success': self.success,
            'mode': mode,
            'human_chunks': self.human_chunk_count(chunk_len),
            'spans': self.spans(),
            'frame_ver': self.frame_ver,
        }


class FlowDAgger:
    """Interactive FlowDAgger session composing an `EnvAdapter` and a pure-ML `FlowDAggerTrainer`."""

    _ADAPTER_ATTRS = frozenset({
        'env', 'title', 'is_discrete', 'action_dim', 'action_chunk_len',
        'action_names', 'spatial_mode', 'pad_mode', 'default_feedback',
    })
    _TRAINER_ATTRS = frozenset({
        'policy', 'device', 'is_flow_dagger', 'interventions',
        'critiques', 'autonomous', 'loss_history',
    })

    def __init__(
        self,
        policy: ACT | None = None,
        env = None,
        *,
        adapter: EnvAdapter | None = None,
        trainer: FlowDAggerTrainer | None = None,
        trajectories: Sequence[dict[str, Any]] | None = None,
        action_dim: int | None = None,
        action_chunk_len: int | None = None,
        flow_steps: int = 10,
        reverse_fixed_point_steps: int = 5,
        lr: float = 2e-3,
        auto_attach_steering: bool = True,
        device: str | torch.device | None = None,
        save_path: str = 'flowdagger_session.pt',
        **adapter_kwargs,
    ):
        fallback_dim = getattr(policy, 'dim_action', None)
        if not exists(fallback_dim) and trajectories:
            fallback_dim = to_np(trajectories[0]['actions']).shape[-1]

        self.adapter = adapter or EnvAdapter(
            env,
            action_dim = action_dim,
            action_chunk_len = default(action_chunk_len, getattr(policy, 'action_chunk_len', None)),
            fallback_action_dim = fallback_dim,
            **adapter_kwargs,
        )
        self.trainer = trainer or FlowDAggerTrainer(
            policy,
            self.adapter,
            flow_steps = flow_steps,
            reverse_fixed_point_steps = reverse_fixed_point_steps,
            lr = lr,
            auto_attach_steering = auto_attach_steering,
            device = device,
            save_path = save_path,
        )

        self.trajectories: list[Trajectory] = []
        self.eval_history: list[dict[str, Any]] = []
        self.eval_seeds: list[int] = []
        self._live: LiveEpisode | None = None
        self._lock = threading.Lock()
        self._next_seed = 0

        for i, item in enumerate(trajectories or ()):
            self.add_offline_trajectory(item, name = item.get('name', f'traj_{i}'))

    def __getattr__(self, name: str):
        if name in self._ADAPTER_ATTRS:
            return getattr(self.adapter, name)
        if name in self._TRAINER_ATTRS:
            return getattr(self.trainer, name)
        raise AttributeError(f'{type(self).__name__!r} has no attribute {name!r}')

    @classmethod
    def from_env(
        cls,
        env_or_id,
        *,
        policy: ACT | None = None,
        chunk: int | None = None,
        dim: int = 64,
        heads: int = 4,
        depth: int = 2,
        pretrain_demos: int = 0,
        pretrain_steps: int = 250,
        pretrain_noise: float = 0.2,
        init_rollouts: int = 1,
        seed: int = 0,
        device: str = 'cpu',
        **kwargs,
    ) -> FlowDAgger:
        """One-line factory for any Gymnasium env instance or env ID string."""
        env = make_env_from_id(env_or_id)
        preset = resolve_env_preset(env)
        chunk_len = int(default(chunk, preset.get('default_chunk', 8)))

        obs0, _ = env.reset(seed = seed)
        obs_dim = len(flat_obs(obs0))
        act_space = env.action_space
        is_discrete = hasattr(act_space, 'n') and not hasattr(act_space, 'low')
        act_dim = int(act_space.n) if is_discrete else int(act_space.shape[0])

        if not exists(policy):
            torch.manual_seed(seed)
            policy = ACT(
                dim = dim,
                dim_joint_state = obs_dim,
                dim_action = act_dim,
                action_chunk_len = chunk_len,
                flow_policy = True,
                xm_candidates = 1,
                image_model = torch.nn.Identity(),
                heads = heads,
                encoder_depth = depth,
                decoder_depth = depth,
            ).to(device)

        session = cls(policy, env, action_chunk_len = chunk_len, device = device, **kwargs)
        has_teacher = exists(session.adapter.pretrain_fn) or exists(session.adapter.oracle_fn)
        if pretrain_demos > 0 and has_teacher:
            session.pretrain_base(
                num_demos = pretrain_demos,
                steps = pretrain_steps,
                action_noise = pretrain_noise,
                seed = seed,
            )

        session.eval_seeds = [seed + 100 + i for i in range(max(init_rollouts, 4))]
        for i in range(init_rollouts):
            session.rollout(use_steering = False, seed = seed + 100 + i)
        if init_rollouts > 0:
            session.record_baseline_eval()

        return session

    def pretrain_base(self, **kwargs):
        return self.trainer.pretrain_base(**kwargs)

    def save(self, path: str | Path | None = None) -> str:
        return self.trainer.save(path)

    def _steered(self, ch: ChunkRecord) -> np.ndarray | None:
        return self.trainer.steered_from_encoded(ch.encoded, ch.mask)

    def _refresh_latest_steered(self):
        if self.is_flow_dagger and self.trajectories:
            for ch in self.trajectories[-1].chunks:
                ch.steered_actions = self._steered(ch)

    def invert_chunk(self, ch: ChunkRecord, actions: np.ndarray) -> dict[str, Any]:
        enc_a, w_star, recon, mse, norm = self.trainer.invert_actions(actions, ch.encoded, ch.mask)
        ch.edited_actions = enc_a.copy()
        if not exists(w_star):
            return {'recon_actions': None, 'recon_mse': None, 'noise_norm': None}
        ch.inverted_noise, ch.recon_actions, ch.recon_mse, ch.noise_norm = w_star, recon, mse, norm
        return {'recon_actions': recon.tolist(), 'recon_mse': mse, 'noise_norm': norm}

    # offline trajectories

    def add_offline_trajectory(self, data: dict[str, Any], name: str | None = None) -> Trajectory:
        actions = to_np(data['actions'])
        assert actions.ndim == 2 and actions.shape[1] == self.action_dim

        T, H = len(actions), self.action_chunk_len
        js_all = to_np(data['joint_states']) if exists(data.get('joint_states')) else None
        frames = [f if isinstance(f, bytes) else encode_jpeg(f) for f in (data.get('frames') or ())]
        positions = to_np(data['positions']) if exists(data.get('positions')) else None

        if not exists(positions) and self.adapter.spatial_dims:
            deltas = actions[:, list(self.adapter.spatial_dims)] * self.adapter.spatial_scale
            if deltas.shape[1] < 3:
                deltas = np.pad(deltas, ((0, 0), (0, 3 - deltas.shape[1])))
            positions = np.vstack([np.zeros((1, 3), dtype = np.float32), np.cumsum(deltas, axis = 0)])

        chunks = []
        for s in range(0, T, H):
            seg = pad_chunk(actions[s:s + H], H)
            kw = {}
            if exists(js_all) and exists(self.policy):
                kw = {
                    'joint_state': torch.from_numpy(js_all[min(s, len(js_all) - 1)])[None].to(self.device),
                    'state_tokens': torch.zeros(1, 1, self.policy.dim, device = self.device),
                }
            enc, mask = self.policy.encode(**kw) if (exists(self.policy) and kw) else (None, None)
            ch = ChunkRecord(s, kw, seg.copy(), seg.copy(), encoded = enc.detach() if exists(enc) else None, mask = mask)
            ch.steered_actions = self._steered(ch)
            chunks.append(ch)

        tid = len(self.trajectories)
        traj = Trajectory(
            id = tid,
            name = name or f'offline_{tid}',
            mode = 'offline',
            seed = None,
            chunks = chunks,
            frames = frames,
            positions = positions,
            goal = to_np(data['goal']) if exists(data.get('goal')) else None,
            success = bool(data.get('success', False)),
            steps = T,
        )
        self.trajectories.append(traj)
        return traj

    # deterministic evaluation & rollouts

    @torch.no_grad()
    def evaluate_policy(self, *, use_steering: bool = True, seeds: list[int] | None = None) -> dict[str, Any]:
        assert exists(self.env) and exists(self.policy)
        seeds = list(seeds or self.eval_seeds or [t.seed for t in self.trajectories if exists(t.seed)][:4] or [100, 101, 102, 103])
        self.eval_seeds = seeds

        per_seed = []
        with self.adapter.headless(), torch.random.fork_rng():
            for s in seeds:
                torch.manual_seed(int(s))
                obs, _ = self.env.reset(seed = s)
                total_r, steps, done, success = 0., 0, False, False

                while not done:
                    acts, _, _, _ = self.trainer.sample(self.trainer.obs_kwargs(obs), use_steering = use_steering)
                    for h in range(self.action_chunk_len):
                        obs, r, term, trunc, info, _, _ = self.adapter.step_env(acts[h])
                        total_r += r
                        steps += 1
                        done = term or trunc
                        if done:
                            success = self.adapter.is_success(total_r, term, trunc, info)
                            break

                per_seed.append({'seed': s, 'reward': total_r, 'success': success, 'steps': steps})

        return _summarize_eval(per_seed)

    def record_baseline_eval(self) -> dict[str, Any]:
        if self.eval_history:
            return self.eval_history[0]

        base_trajs = [t for t in self.trajectories if t.mode == 'base' and exists(t.seed)]
        if base_trajs and (not self.eval_seeds or len(base_trajs) >= len(self.eval_seeds)):
            self.eval_seeds = [t.seed for t in base_trajs[:4]]
            ev = _summarize_eval([
                {'seed': t.seed, 'reward': t.total_reward, 'success': t.success, 'steps': t.steps}
                for t in base_trajs[:4]
            ])
        else:
            ev = self.evaluate_policy(use_steering = False)

        self.eval_history = [{'round': 0, 'label': 'Base', 'num_interventions': 0, **ev}]
        return self.eval_history[0]

    def _rollout_env(
        self,
        *,
        seed: int,
        use_steering: bool = False,
        overrides: dict[int, np.ndarray] | None = None,
        prior: list[ChunkRecord] | None = None,
        prior_frames: list[Any] | None = None,
    ):
        assert exists(self.env), 'live rollout requires an `env`'
        overrides = overrides or {}
        first_ov = min(overrides) if overrides else -1

        orig_cam = getattr(self.env, 'camera', None)
        can_skip = bool(orig_cam) and first_ov > 0 and bool(prior_frames)
        if can_skip:
            self.env.camera = False

        obs, _ = self.env.reset(seed = seed)
        self.adapter.refresh_camera()
        pos0, goal = self.adapter.pos_fn(self.env, obs)
        positions = [pos0] if exists(pos0) else []
        frames = [prior_frames[0]] if can_skip else ([f] if exists(f := self.adapter.raw_frame()) else [])
        chunks, total_r, steps, done, success, ci = [], 0., 0, False, False, 0

        try:
            with torch.random.fork_rng():
                torch.manual_seed(int(seed))
                while not done:
                    if can_skip and ci == first_ov:
                        self.env.camera = orig_cam

                    kw = self.trainer.obs_kwargs(obs)
                    reuse = exists(prior) and ci < len(prior) and (ci in overrides or ci < first_ov)

                    if reuse:
                        raw_exec = overrides.get(ci, prior[ci].edited_actions)
                        exec_a = np.asarray([self.adapter.encode_action(a) for a in raw_exec], dtype = np.float32)
                        ch = prior[ci].clone(start = steps, edited_actions = exec_a)
                    else:
                        base_a, noise, enc, mask = self.trainer.sample(kw, use_steering = use_steering)
                        exec_a = (
                            np.asarray([self.adapter.encode_action(a) for a in overrides[ci]], dtype = np.float32)
                            if ci in overrides else base_a.copy()
                        )
                        ch = ChunkRecord(steps, kw, base_a, exec_a.copy(), noise, enc, mask)

                    if self.loss_history:
                        ch.steered_actions = self._steered(ch)

                    for h in range(self.action_chunk_len):
                        obs, r, term, trunc, info, pos, g = self.adapter.step_env(exec_a[h])
                        total_r += r
                        steps += 1
                        if exists(pos):
                            positions.append(pos)
                        if exists(g):
                            goal = g

                        if can_skip and ci < first_ov and steps < len(prior_frames):
                            frames.append(prior_frames[steps])
                        elif exists(fr := self.adapter.raw_frame()):
                            frames.append(fr)

                        done = term or trunc
                        if done:
                            success = self.adapter.is_success(total_r, term, trunc, info)
                            break

                    chunks.append(ch)
                    ci += 1
        finally:
            if exists(orig_cam):
                self.env.camera = orig_cam

        pos_arr = np.asarray(positions, dtype = np.float32) if positions else None
        return chunks, frames, pos_arr, goal, success, total_r, steps

    def rollout(self, *, use_steering: bool = False, seed: int | None = None, auto_anchor: bool = True) -> Trajectory:
        if not exists(seed):
            seed, self._next_seed = self._next_seed, self._next_seed + 1

        chunks, frames, pos, goal, success, total_r, steps = self._rollout_env(seed = seed, use_steering = use_steering)
        mode = 'steered' if use_steering else 'base'
        tid = len(self.trajectories)
        traj = Trajectory(tid, f'{mode} #{tid} (seed {seed})', mode, seed, chunks, frames, pos, goal, success, total_r, steps)
        self.trajectories.append(traj)

        if success and auto_anchor:
            self.accept_autonomous(traj.id)
        return traj

    # unified in-place live episode & multi-takeover engine

    def start_episode(
        self,
        *,
        seed: int | None = None,
        use_steering: bool = True,
        traj_id: int | None = None,
        step: int | None = None,
    ) -> dict[str, Any]:
        """Start an in-place live episode, or branch from an existing trajectory at `step`."""
        assert exists(self.env), 'live episode requires an `env`'
        prefix_chunks: list[ChunkRecord] = []
        total_r, steps, done = 0., 0, False
        source_reward: float | None = None

        if exists(traj_id):
            traj = self.trajectories[traj_id]
            assert exists(traj.seed), 'branching requires a seeded live trajectory'
            seed = traj.seed
            source_reward = traj.total_reward
            target = min(max(0, int(default(step, 0))), max(0, traj.steps - 1)) if traj.steps > 0 else 0

            with self.adapter.headless():
                obs, _ = self.env.reset(seed = seed)
                self.adapter.refresh_camera()
                pos0, goal = self.adapter.pos_fn(self.env, obs)
                positions = [pos0] if exists(pos0) else []
                frames = [traj.frames[0]] if traj.frames else ([f] if exists(f := self.adapter.raw_frame()) else [])

                for src in traj.chunks:
                    if steps >= target or done:
                        break
                    take = min(len(src.edited_actions), target - steps)
                    ch = src.clone(start = steps)
                    for a in src.edited_actions[:take]:
                        obs, r, term, trunc, _, pos, g = self.adapter.step_env(a)
                        total_r += r
                        steps += 1
                        if exists(pos):
                            positions.append(pos)
                        if exists(g):
                            goal = g
                        if steps < len(traj.frames):
                            frames.append(traj.frames[steps])
                        if term or trunc:
                            done = True
                            break
                    if take == len(src.edited_actions):
                        prefix_chunks.append(ch)
        else:
            if not exists(seed):
                seed, self._next_seed = self._next_seed, self._next_seed + 1
            obs, _ = self.env.reset(seed = seed)
            self.adapter.refresh_camera()
            pos0, goal = self.adapter.pos_fn(self.env, obs)
            positions = [pos0] if exists(pos0) else []
            frames = [f] if exists(f := self.adapter.raw_frame()) else []
            if self.eval_history:
                source_reward = next((p['reward'] for p in self.eval_history[-1]['per_seed'] if p['seed'] == seed), None)

        raw_live = self.adapter.raw_frame()
        live_jpg = encode_jpeg(raw_live, quality = 62) if exists(raw_live) else (encode_jpeg(frames[-1], quality = 62) if frames else b'')

        self._live = LiveEpisode(
            seed = seed,
            use_steering = bool(use_steering and self.is_flow_dagger),
            obs = obs,
            goal = goal,
            positions = positions,
            frames = frames,
            chunks = prefix_chunks,
            frame = live_jpg,
            source_reward = source_reward,
            total_reward = total_r,
            steps = steps,
            done = done,
        )
        return self._live.telemetry('policy', self.action_chunk_len)

    def step_episode(self, *, action = None, label: str = '') -> dict[str, Any]:
        """Advance live episode by 1 step: `action = None` steps policy, `action != None` takes over in-place."""
        assert exists(self._live), 'no active live episode'
        ep = self._live
        H = self.action_chunk_len
        is_human = exists(action)

        if not ep.done:
            if is_human:
                ep.policy_buf = None
                ep.policy_pos = 0
                if not exists(ep.active_human):
                    ep.active_human = HumanSegment(start_step = ep.steps, end_step = ep.steps)

                seg = ep.active_human
                enc_a = self.adapter.encode_action(action)
                if len(seg.actions) % H == 0:
                    seg.obs.append(self.trainer.obs_kwargs(ep.obs, feedback = label or None))
                    seg.starts.append(ep.steps)
                    seg.labels.append(label.strip() or 'human takeover')
                seg.actions.append(enc_a)
                exec_a = enc_a
            else:
                ep.close_human()
                if not exists(ep.policy_buf) or ep.policy_pos >= len(ep.policy_buf):
                    kw = self.trainer.obs_kwargs(ep.obs)
                    acts, noise, enc, mask = self.trainer.sample(kw, use_steering = ep.use_steering)
                    ep.chunks.append(ChunkRecord(ep.steps, kw, acts.copy(), acts.copy(), noise, enc, mask))
                    ep.policy_buf = acts
                    ep.policy_pos = 0
                exec_a = ep.policy_buf[ep.policy_pos]
                ep.policy_pos += 1

            ep.record_step(self.adapter, exec_a, encode_frame = True)

        return ep.telemetry('human' if is_human else 'policy', H)

    def finish_episode(
        self,
        *,
        hand_back: bool = False,
        use_steering: bool | None = None,
        auto_commit: str = 'gate',
    ) -> dict[str, Any]:
        """Finish live episode, batch-invert all takeover spans (a* -> w*), and gate commits to D_int."""
        assert exists(self._live), 'no active live episode'
        ep, self._live = self._live, None
        H = self.action_chunk_len
        steer = ep.use_steering if not exists(use_steering) else bool(use_steering and self.is_flow_dagger)

        ep.close_human()

        while hand_back and not ep.done:
            kw = self.trainer.obs_kwargs(ep.obs)
            acts, noise, enc, mask = self.trainer.sample(kw, use_steering = steer)
            ep.chunks.append(ChunkRecord(ep.steps, kw, acts.copy(), acts.copy(), noise, enc, mask))
            for h in range(H):
                ep.record_step(self.adapter, acts[h], encode_frame = False)
                if ep.done:
                    break

        all_obs, all_arrs, all_starts, all_labels = [], [], [], []
        for seg in ep.human_segments:
            for k in range(len(seg.obs)):
                arr = pad_chunk(np.asarray(seg.actions[k * H:(k + 1) * H], dtype = np.float32), H)
                all_obs.append(seg.obs[k])
                all_arrs.append(arr)
                all_starts.append(seg.starts[k])
                all_labels.append(seg.labels[k])

        if all_arrs:
            enc_b, mask_b, w_b, recon_b, base_b = self.trainer.batch_invert_chunks(all_obs, all_arrs)
            for k, arr in enumerate(all_arrs):
                ch = ChunkRecord(
                    start = all_starts[k],
                    obs_kwargs = all_obs[k],
                    base_actions = base_b[k] if exists(base_b) else arr.copy(),
                    edited_actions = arr.copy(),
                    encoded = enc_b[k:k + 1].detach() if exists(enc_b) else None,
                    mask = mask_b[k:k + 1].detach() if exists(mask_b) else None,
                    is_takeover = True,
                    label = all_labels[k],
                )
                if exists(w_b):
                    ch.inverted_noise = w_b[k:k + 1].detach()
                    ch.recon_actions = recon_b[k]
                    ch.recon_mse = float(np.mean((recon_b[k] - arr) ** 2))
                    ch.noise_norm = float(w_b[k:k + 1].norm().item())
                ep.chunks.append(ch)

        ep.chunks.sort(key = lambda c: c.start)

        has_human = bool(all_arrs)
        mode = 'takeover' if has_human else ('steered' if steer else 'base')
        tid = len(self.trajectories)
        traj = Trajectory(
            id = tid,
            name = f'{mode} #{tid} (seed {ep.seed})',
            mode = mode,
            seed = ep.seed,
            chunks = ep.chunks,
            frames = ep.frames,
            positions = np.asarray(ep.positions, dtype = np.float32) if ep.positions else None,
            goal = ep.goal,
            success = ep.success,
            total_reward = ep.total_reward,
            steps = ep.steps,
        )
        self.trajectories.append(traj)

        src_r = ep.source_reward
        beat_source = exists(src_r) and traj.total_reward > float(src_r) + 1.0
        passes_gate = traj.success or beat_source or (not exists(src_r) and traj.total_reward > 0)
        should_commit = has_human and (auto_commit == 'always' or (auto_commit == 'gate' and passes_gate))

        added, staged, mses, norms = 0, 0, [], []
        for ci, ch in enumerate(traj.chunks):
            if not ch.is_takeover:
                continue
            if exists(ch.recon_mse):
                mses.append(ch.recon_mse)
            if exists(ch.noise_norm):
                norms.append(ch.noise_norm)

            if should_commit:
                ch.committed = True
                self.interventions[(tid, ci)] = self._intervention_entry(tid, ci, ch)
                added += 1
            else:
                staged += 1

        if traj.success:
            self.accept_autonomous(tid)

        return {
            'trajectory': traj.to_dict(),
            'added_chunks': added,
            'staged_chunks': staged,
            'auto_committed': bool(should_commit),
            'num_interventions': len(self.interventions),
            'num_autonomous': len(self.autonomous),
            'source_reward': float(src_r) if exists(src_r) else None,
            'mean_recon_mse': float(np.mean(mses)) if mses else None,
            'mean_noise_norm': float(np.mean(norms)) if norms else None,
        }

    # backwards-compatible takeover aliases

    def start_takeover(self, traj_id: int, chunk_idx: int | None = None, *, step: int | None = None) -> dict[str, Any]:
        target = step if exists(step) else int(chunk_idx or 0) * self.action_chunk_len
        return self.start_episode(traj_id = traj_id, step = target, use_steering = len(self.eval_history) > 1)

    def step_takeover(self, action, *, label: str = '') -> dict[str, Any]:
        return self.step_episode(action = action, label = label)

    def finish_takeover(self, *, hand_back: bool = True, use_steering: bool = True) -> dict[str, Any]:
        return self.finish_episode(hand_back = hand_back, use_steering = use_steering, auto_commit = 'always')

    def commit_trajectory(self, traj_id: int) -> dict[str, Any]:
        """Commit staged takeover chunks of `traj_id` into D_int."""
        traj = self.trajectories[traj_id]
        added = 0
        for ci, ch in enumerate(traj.chunks):
            if ch.is_takeover and not ch.committed:
                ch.committed = True
                self.interventions[(traj_id, ci)] = self._intervention_entry(traj_id, ci, ch)
                added += 1
        return {'added_chunks': added, 'num_interventions': len(self.interventions), 'trajectory': traj.to_dict()}

    def revert_last_adapt(self) -> dict[str, Any]:
        """Safely roll back the last SteeringNetwork training step."""
        ok = self.trainer.revert_steering()
        if ok:
            if len(self.eval_history) > 1:
                self.eval_history.pop()
            self._refresh_latest_steered()
        return {'reverted': ok, 'can_revert': self.trainer.can_revert, 'eval_history': self.eval_history}

    # interventions, oracle assist, critiques, and adaptation

    @staticmethod
    def _intervention_entry(traj_id: int, chunk_idx: int, ch: ChunkRecord) -> dict[str, Any]:
        return {
            'traj_id': traj_id,
            'chunk_idx': chunk_idx,
            'obs_kwargs': ch.obs_kwargs,
            'encoded': ch.encoded.detach().cpu() if exists(ch.encoded) else None,
            'mask': ch.mask.detach().cpu() if exists(ch.mask) else None,
            'actions': torch.from_numpy(ch.edited_actions).float(),
            'noise_target': ch.inverted_noise.detach().cpu() if exists(ch.inverted_noise) else None,
            'recon_mse': ch.recon_mse,
            'label': ch.label,
        }

    def discard_interventions(self, traj_id: int) -> dict[str, Any]:
        keys = [k for k in self.interventions if k[0] == traj_id]
        for k in keys:
            del self.interventions[k]
        if 0 <= traj_id < len(self.trajectories):
            for ch in self.trajectories[traj_id].chunks:
                ch.committed = False
        return {'removed': len(keys), 'num_interventions': len(self.interventions)}

    def oracle_chunk(self, traj_id: int, chunk_idx: int) -> np.ndarray:
        assert exists(self.env) and exists(self.adapter.oracle_fn), 'no `oracle_fn` configured for this environment'
        traj = self.trajectories[traj_id]
        assert exists(traj.seed), 'oracle assist requires a seeded live trajectory'

        with self.adapter.headless():
            obs, _ = self.env.reset(seed = traj.seed)
            for ci in range(chunk_idx):
                for a in traj.chunks[ci].edited_actions:
                    obs, _, term, trunc, _ = self.env.step(self.adapter.decode_action(a))
                    if term or trunc:
                        break

            acts = []
            for _ in range(self.action_chunk_len):
                a = self.adapter.encode_action(self.adapter.oracle_fn(self.env, obs))
                acts.append(a)
                obs, _, term, trunc, _ = self.env.step(self.adapter.decode_action(a))
                if term or trunc:
                    break

        return pad_chunk(np.asarray(acts, dtype = np.float32), self.action_chunk_len)

    def preview(self, traj_id: int, chunk_idx: int, edited_actions: np.ndarray, *, resimulate: bool = True) -> dict[str, Any]:
        traj = self.trajectories[traj_id]
        inv = self.invert_chunk(traj.chunks[chunk_idx], edited_actions)

        if resimulate and exists(self.env) and exists(traj.seed):
            overrides = {
                i: c.edited_actions
                for i, c in enumerate(traj.chunks)
                if i == chunk_idx or c.committed or not np.allclose(c.edited_actions, c.base_actions)
            }
            traj.chunks, traj.frames, traj.positions, traj.goal, traj.success, traj.total_reward, traj.steps = self._rollout_env(
                seed = traj.seed,
                use_steering = (traj.mode == 'steered'),
                overrides = overrides,
                prior = traj.chunks,
                prior_frames = traj.frames,
            )
            if chunk_idx < len(traj.chunks):
                inv = self.invert_chunk(traj.chunks[chunk_idx], edited_actions)

        return {'inversion': inv, 'trajectory': traj.to_dict()}

    def commit_correction(self, traj_id: int, chunk_idx: int, edited_actions: np.ndarray, label: str = '') -> dict[str, Any]:
        traj = self.trajectories[traj_id]
        ch = traj.chunks[chunk_idx]
        inv = self.invert_chunk(ch, edited_actions)
        ch.committed, ch.label = True, label.strip()
        self.interventions[(traj_id, chunk_idx)] = self._intervention_entry(traj_id, chunk_idx, ch)
        return {'inversion': inv, 'num_interventions': len(self.interventions), 'trajectory': traj.to_dict()}

    def accept_autonomous(self, traj_id: int) -> int:
        traj = self.trajectories[traj_id]
        if not traj.anchored:
            for ci, ch in enumerate(traj.chunks):
                if exists(ch.encoded) and exists(ch.noise):
                    self.autonomous.append({
                        'traj_id': traj_id,
                        'chunk_idx': ci,
                        'obs_vec': self.trainer.obs_vec(ch.obs_kwargs, ch.encoded),
                        'encoded': ch.encoded.detach().cpu(),
                        'mask': ch.mask.detach().cpu() if exists(ch.mask) else None,
                        'noise_target': ch.noise.detach().cpu(),
                        'actions': torch.from_numpy(ch.base_actions).float(),
                    })
            traj.anchored = True
        return len(self.autonomous)

    def critique(self, traj_id: int, chunk_idx: int, score: int) -> dict[str, Any]:
        ch = self.trajectories[traj_id].chunks[chunk_idx]
        s = 1 if score > 0 else (-1 if score < 0 else 0)
        ch.critique = s
        key = (traj_id, chunk_idx)

        if s == 0:
            self.critiques.pop(key, None)
        else:
            self.critiques[key] = {
                'traj_id': traj_id,
                'chunk_idx': chunk_idx,
                'score': s,
                'obs_vec': self.trainer.obs_vec(ch.obs_kwargs, ch.encoded),
                'encoded': ch.encoded.detach().cpu() if exists(ch.encoded) else None,
                'mask': ch.mask.detach().cpu() if exists(ch.mask) else None,
                'actions': torch.from_numpy(ch.edited_actions).float(),
                'noise': ch.noise.detach().cpu() if exists(ch.noise) else None,
            }

        return {
            'traj_id': traj_id,
            'chunk_idx': chunk_idx,
            'critique': s,
            'num_critiques': len(self.critiques),
            'num_good': sum(1 for v in self.critiques.values() if v['score'] > 0),
            'num_bad': sum(1 for v in self.critiques.values() if v['score'] < 0),
        }

    def _recent_states(self):
        return [
            (self.trainer.obs_vec(ch.obs_kwargs, ch.encoded), ch.encoded.detach().cpu(), ch.mask.detach().cpu() if exists(ch.mask) else None)
            for tr in reversed(self.trajectories[-10:])
            for ch in tr.chunks
            if exists(ch.encoded)
        ]

    def _anchor_solved_seeds(self, per_seed: list[dict[str, Any]]):
        anchored = {a.get('seed') for a in self.autonomous if exists(a.get('seed'))}
        with self.adapter.headless():
            for item in per_seed:
                if not item['success'] or item['seed'] in anchored:
                    continue
                with torch.random.fork_rng():
                    torch.manual_seed(int(item['seed']))
                    obs, _ = self.env.reset(seed = item['seed'])
                    done = False
                    while not done:
                        kw = self.trainer.obs_kwargs(obs)
                        acts, noise, enc, mask = self.trainer.sample(kw, use_steering = True)
                        self.autonomous.append({
                            'seed': item['seed'],
                            'obs_vec': self.trainer.obs_vec(kw, enc),
                            'encoded': enc.detach().cpu(),
                            'mask': mask.detach().cpu() if exists(mask) else None,
                            'noise_target': noise.detach().cpu(),
                            'actions': torch.from_numpy(acts).float(),
                        })
                        for h in range(self.action_chunk_len):
                            obs, _, term, trunc, _ = self.env.step(self.adapter.decode_action(acts[h]))
                            if term or trunc:
                                done = True
                                break

    def adapt(
        self,
        steps: int = 260,
        batch_size: int = 64,
        lr: float | None = None,
        evaluate: bool = True,
        rollout_next: bool = False,
    ) -> dict[str, Any]:
        if evaluate and exists(self.env) and not self.eval_history:
            self.record_baseline_eval()

        extra = self._recent_states() if self.critiques else []
        losses = self.trainer.adapt(steps = steps, batch_size = batch_size, lr = lr, extra_states = extra)
        self._refresh_latest_steered()

        out: dict[str, Any] = {'losses': losses, 'final_loss': losses[-1], 'total_steps': len(self.loss_history)}

        if evaluate and exists(self.env):
            ev = self.evaluate_policy(use_steering = self.is_flow_dagger)
            if self.is_flow_dagger:
                self._anchor_solved_seeds(ev['per_seed'])

            rnd = len(self.eval_history)
            entry = {
                'round': rnd,
                'label': f'R{rnd}',
                'num_interventions': len(self.interventions),
                'num_critiques': len(self.critiques),
                'num_feedback': len(self.interventions) + len(self.critiques),
                **ev,
            }
            self.eval_history.append(entry)
            base = self.eval_history[0]

            delta_r = float(entry['mean_reward'] - base['mean_reward'])
            delta_s = float(entry['success_rate'] - base['success_rate'])
            out.update({
                'eval': entry,
                'base_eval': base,
                'delta_reward': delta_r,
                'delta_success': delta_s,
                'improved': bool(delta_r > 1e-3 or delta_s > 1e-3),
            })

            if rollout_next:
                failing = [p for p in ev['per_seed'] if not p['success']]
                next_seed = min(failing, key = lambda p: p['reward'])['seed'] if failing else ev['per_seed'][0]['seed']
                t_next = self.rollout(use_steering = self.is_flow_dagger, seed = next_seed, auto_anchor = False)
                out['next_trajectory'] = t_next.to_dict()
                out['next_seed'] = next_seed

        return out

    # JSON serialization

    def serialize_state(self) -> dict[str, Any]:
        return {
            **self.adapter.ui_spec(),
            'has_policy': exists(self.policy),
            'is_flow_dagger': self.is_flow_dagger,
            'can_revert': self.trainer.can_revert,
            'flow_steps': self.trainer.flow_steps,
            'reverse_fp_steps': self.trainer.reverse_fixed_point_steps,
            'base_params': self.trainer.base_param_count,
            'steering_params': self.trainer.steering_param_count,
            'num_interventions': len(self.interventions),
            'num_autonomous': len(self.autonomous),
            'num_critiques': len(self.critiques),
            'num_good': sum(1 for v in self.critiques.values() if v['score'] > 0),
            'num_bad': sum(1 for v in self.critiques.values() if v['score'] < 0),
            'loss_history': self.loss_history[-200:],
            'eval_history': self.eval_history,
            'eval_seeds': self.eval_seeds,
            'trajectories': [t.summary() for t in self.trajectories],
        }

    def serialize_trajectory(self, traj_id: int) -> dict[str, Any]:
        return self.trajectories[traj_id].to_dict()


FlowDAggerSession = FlowDAgger
