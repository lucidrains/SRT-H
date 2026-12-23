from __future__ import annotations

from dataclasses import dataclass, field
import math
from pathlib import Path
from typing import Callable

import numpy as np
import torch
from torch import Tensor, cat, exp, nn, sigmoid, softmax, tanh
from torch.distributions import Bernoulli, Categorical, Normal
from torch.nn import LayerNorm, Linear, Module, Parameter, Sequential, SiLU
from x_mlps_pytorch import HyperbolicMLP

from suture_warp.assets import default, exists
from suture_warp.knot_env import (
    ACT_DIM,
    ATOMIC_SKILLS,
    KNOT_POS_HI,
    KNOT_POS_LO,
    OBS_DIM,
    TOPO_TARGETS,
    Z0_WORK,
    BimanualKnotEnv,
    FilamentResetState,
    mirror_action,
    mirror_obs,
    verify_topo_target,
)
from suture_warp.knot_physics import N_NODES, is_threaded_through_skin_batch
from suture_warp.topology import KnotAnalysis

# constants

HI_OBS_DIM = 82        # 78 physical state + 3 target topological invariants + 1 normalized time
HI_GOAL_DIM = 9        # uniform continuous goal (node_a, node_b, goal_a[3], goal_b[3], turns)
HI_ACT_DIM = 2 + HI_GOAL_DIM

# helpers

def _orth_init(layer: Linear, gain: float):
    nn.init.orthogonal_(layer.weight, gain = gain)
    nn.init.zeros_(layer.bias)


class ResNormBlock(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.fc = Linear(dim, dim)
        self.act = SiLU()
        _orth_init(self.fc, math.sqrt(2.))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.act(self.fc(self.norm(x)))


def _res_mlp(in_dim: int, hidden: int, out_dim: int | None = None, out_gain: float = 0.05) -> Sequential:
    layers: list[Module] = [Linear(in_dim, hidden), LayerNorm(hidden), SiLU(), ResNormBlock(hidden)]
    _orth_init(layers[0], math.sqrt(2.))
    if exists(out_dim):
        head = Linear(hidden, out_dim)
        _orth_init(head, out_gain)
        layers.append(head)
    return Sequential(*layers)


DEFAULT_HYP_KWARGS: dict = dict(
    depth = 2,
    hyp_mode = 'hyperplane',
    hyp_hybrid = True,
    curvature = 0.25,
    learnable_curvature = True,
    per_layer_curvature = False,
    feature_scaling = True,
    scaling_alpha = 0.95,
    residual = True,
    use_rmsnorm = True,
    activation = 'auto',
    actor_out_scale = 0.5,
    critic_out_scale = 1.5,
    use_fused_kernel = True,
)


def resolve_device(device: str = 'auto') -> torch.device:
    if device == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    return torch.device(device)


def _make_activation(name: str, hyp_mode: str) -> Module:
    if name == 'auto':
        return nn.Tanh() if hyp_mode == 'antipodal' else nn.SiLU()
    if name == 'silu':
        return nn.SiLU()
    if name == 'tanh':
        return nn.Tanh()
    if name == 'relu':
        return nn.ReLU()
    raise ValueError(f'unknown activation {name!r}')


def _hyperbolic_mlp(
    in_dim: int,
    hidden: int,
    out_dim: int,
    *,
    out_gain: float = 0.05,
    squeeze_out: bool = False,
    depth: int = 2,
    hyp_mode: str = 'hyperplane',
    hyp_hybrid: bool = False,
    curvature: float = 0.1,
    learnable_curvature: bool = True,
    per_layer_curvature: bool = False,
    feature_scaling: bool = True,
    scaling_alpha: float = 0.95,
    residual: bool = False,
    use_rmsnorm: bool = False,
    activation: str = 'auto',
    use_fused_kernel: bool = True,
) -> HyperbolicMLP:
    dims = (in_dim, *([hidden] * max(int(depth), 1)), out_dim)
    is_hyperplane = hyp_mode == 'hyperplane'
    return HyperbolicMLP(
        *dims,
        activation = _make_activation(activation, hyp_mode),
        mode = hyp_mode,
        hybrid = bool(hyp_hybrid) and is_hyperplane,
        curvature = float(curvature),
        learnable_curvature = bool(learnable_curvature),
        per_layer_curvature = bool(per_layer_curvature),
        feature_scaling = bool(feature_scaling) and is_hyperplane,
        scaling_alpha = float(scaling_alpha),
        residual = bool(residual),
        use_rmsnorm = bool(use_rmsnorm),
        output_init_scale = float(out_gain),
        squeeze_out = squeeze_out,
        use_fused_kernel = bool(use_fused_kernel),
    )


def _collect_curvature_params(*nets: Module) -> list[Parameter]:
    return [
        p
        for net in nets
        if hasattr(net, 'curvature_parameters')
        for p in net.curvature_parameters()
    ]


def _curvature_summary(actor: Module, critic: Module) -> dict[str, float]:
    out: dict[str, float] = {}
    if hasattr(actor, 'curvature'):
        out['actor'] = float(actor.curvature.detach().mean().item())
    if hasattr(critic, 'curvature'):
        out['critic'] = float(critic.curvature.detach().mean().item())
    return out


# policies

class KnotActorCritic(Module):
    """Uniform 14-DoF actor-critic for Tier-1 atomic skills (HyperbolicMLP or ResNorm)."""

    def __init__(
        self,
        obs_dim: int = OBS_DIM,
        act_dim: int = ACT_DIM,
        hidden: int = 256,
        arch: str = 'hyperbolic',
        hyp_kwargs: dict | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.arch = str(arch)
        self.hyp_kwargs = {**DEFAULT_HYP_KWARGS, **default(hyp_kwargs, {})}

        if self.arch == 'hyperbolic':
            hk = {k: v for k, v in self.hyp_kwargs.items() if k not in ('actor_out_scale', 'critic_out_scale')}
            self.actor = _hyperbolic_mlp(obs_dim, hidden, act_dim, out_gain = self.hyp_kwargs['actor_out_scale'], **hk)
            self.critic = _hyperbolic_mlp(obs_dim, hidden, 1, out_gain = self.hyp_kwargs['critic_out_scale'], squeeze_out = True, **hk)
        elif self.arch == 'resnorm':
            self.actor = _res_mlp(obs_dim, hidden, act_dim, out_gain = 0.05)
            self.critic = _res_mlp(obs_dim, hidden, 1, out_gain = 0.25)
        else:
            raise ValueError(f'unknown arch {self.arch!r}')

        self.log_std = Parameter(torch.full((act_dim,), -1.15))

    @property
    def device(self) -> torch.device:
        return self.log_std.device

    def curvature_parameters(self) -> list[Parameter]:
        return _collect_curvature_params(self.actor, self.critic)

    def curvature_summary(self) -> dict[str, float]:
        return _curvature_summary(self.actor, self.critic)

    def _clamped_std(self, min_log_std: float | Tensor) -> Tensor:
        if isinstance(min_log_std, (int, float)):
            return exp(self.log_std.clamp(min = float(min_log_std), max = -1.05))
        min_ls = min_log_std.to(dtype = self.log_std.dtype, device = self.log_std.device)
        return exp(torch.maximum(self.log_std, min_ls).clamp(max = -1.05))

    def dist_and_value(self, obs: Tensor, min_log_std: float | Tensor = -2.5) -> tuple[Normal, Tensor]:
        dev = self.device
        if obs.device != dev:
            obs = obs.to(dev)
        mean = tanh(self.actor(obs))
        std = self._clamped_std(min_log_std).expand_as(mean)
        val = self.critic(obs)
        if val.ndim > obs.ndim - 1:
            val = val.squeeze(-1)
        return Normal(mean, std, validate_args = False), val

    @torch.no_grad()
    def act(
        self,
        obs: Tensor,
        deterministic: bool = False,
        min_log_std: float | Tensor = -2.5,
    ) -> tuple[Tensor, Tensor, Tensor]:
        out_dev = obs.device
        dev = self.device
        obs_d = obs.to(dev) if out_dev != dev else obs
        mean = tanh(self.actor(obs_d))
        val = self.critic(obs_d)
        if val.ndim > obs_d.ndim - 1:
            val = val.squeeze(-1)
        if out_dev != dev:
            # single fused device->host transfer avoids multiple MPS sync stalls & slow MPS Normal.sample
            packed = cat((mean, val.unsqueeze(-1)), dim = -1).to(out_dev)
            mean, val = packed[..., :-1], packed[..., -1]
            std = self._clamped_std(min_log_std).to(out_dev).expand_as(mean)
        else:
            std = self._clamped_std(min_log_std).expand_as(mean)
        dist = Normal(mean, std, validate_args = False)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), val


class HierarchicalComposerPolicy(Module):
    """End-to-end learned Manager selecting `(skill_id, mirror, goal_z)` freely over all Tier-1 skills."""

    def __init__(
        self,
        obs_dim: int = HI_OBS_DIM,
        n_skills: int = len(ATOMIC_SKILLS),
        goal_dim: int = HI_GOAL_DIM,
        hidden: int = 256,
        arch: str = 'hyperbolic',
        hyp_kwargs: dict | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.n_skills = int(n_skills)
        self.goal_dim = int(goal_dim)
        self.hidden = int(hidden)
        self.arch = str(arch)
        self.hyp_kwargs = {**DEFAULT_HYP_KWARGS, **default(hyp_kwargs, {})}

        if self.arch == 'hyperbolic':
            hk = {k: v for k, v in self.hyp_kwargs.items() if k not in ('actor_out_scale', 'critic_out_scale')}
            self.actor = _hyperbolic_mlp(obs_dim, hidden, n_skills + 1 + goal_dim, out_gain = self.hyp_kwargs['actor_out_scale'], **hk)
            self.critic = _hyperbolic_mlp(obs_dim, hidden, 1, out_gain = self.hyp_kwargs['critic_out_scale'], squeeze_out = True, **hk)
        elif self.arch == 'resnorm':
            self.actor_trunk = _res_mlp(obs_dim, hidden)
            self.skill_head = Linear(hidden, n_skills)
            self.mirror_head = Linear(hidden, 1)
            self.goal_head = Linear(hidden, goal_dim)
            for head in (self.skill_head, self.mirror_head, self.goal_head):
                _orth_init(head, 0.05)
            self.critic = _res_mlp(obs_dim, hidden, 1, out_gain = 0.25)
        else:
            raise ValueError(f'unknown arch {self.arch!r}')

        self.goal_log_std = Parameter(torch.zeros(goal_dim))

    @property
    def device(self) -> torch.device:
        return self.goal_log_std.device

    def curvature_parameters(self) -> list[Parameter]:
        actor_mod = self.actor if self.arch == 'hyperbolic' else self.actor_trunk
        return _collect_curvature_params(actor_mod, self.critic)

    def curvature_summary(self) -> dict[str, float]:
        actor_mod = self.actor if self.arch == 'hyperbolic' else self.actor_trunk
        return _curvature_summary(actor_mod, self.critic)

    def _raw_and_value(self, obs: Tensor) -> tuple[Tensor, Tensor]:
        if self.arch == 'hyperbolic':
            raw = self.actor(obs)
        else:
            h = self.actor_trunk(obs)
            raw = cat((self.skill_head(h), self.mirror_head(h), self.goal_head(h)), dim = -1)
        val = self.critic(obs)
        if val.ndim > obs.ndim - 1:
            val = val.squeeze(-1)
        return raw, val

    def _build_dists(
        self,
        raw: Tensor,
        goal_std: Tensor,
        eps_skill: float = 0.0,
    ) -> tuple[Categorical, Bernoulli, Normal]:
        s_logits = raw[..., :self.n_skills].clamp(-15., 15.)
        m_logits = raw[..., self.n_skills].clamp(-15., 15.)
        goal_raw = raw[..., self.n_skills + 1:]

        if eps_skill > 0.:
            s_probs = (1. - eps_skill) * softmax(s_logits, dim = -1) + eps_skill / self.n_skills
            m_probs = (1. - eps_skill) * sigmoid(m_logits) + 0.5 * eps_skill
            skill_dist = Categorical(probs = s_probs.clamp(min = 1e-6), validate_args = False)
            mirror_dist = Bernoulli(probs = m_probs.clamp(min = 1e-6, max = 1. - 1e-6), validate_args = False)
        else:
            skill_dist = Categorical(logits = s_logits, validate_args = False)
            mirror_dist = Bernoulli(logits = m_logits, validate_args = False)

        goal_mean = tanh(goal_raw)
        return skill_dist, mirror_dist, Normal(goal_mean, goal_std.expand_as(goal_mean), validate_args = False)

    def dists_and_value(
        self,
        obs: Tensor,
        min_log_std: float = -2.2,
        eps_skill: float = 0.0,
    ) -> tuple[Categorical, Bernoulli, Normal, Tensor]:
        dev = self.device
        if obs.device != dev:
            obs = obs.to(dev)
        raw, val = self._raw_and_value(obs)
        goal_std = exp(self.goal_log_std.clamp(min = min_log_std, max = 0.05))
        s_dist, m_dist, g_dist = self._build_dists(raw, goal_std, eps_skill = eps_skill)
        return s_dist, m_dist, g_dist, val

    def evaluate_actions(
        self,
        obs: Tensor,
        act_packed: Tensor,
        min_log_std: float = -2.2,
        eps_skill: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor, Tensor]:
        dev = self.device
        if act_packed.device != dev:
            act_packed = act_packed.to(dev)
        s_dist, m_dist, g_dist, val = self.dists_and_value(obs, min_log_std = min_log_std, eps_skill = eps_skill)
        s_id, mir, gz = act_packed[..., 0].long(), act_packed[..., 1], act_packed[..., 2:]
        logp = s_dist.log_prob(s_id) + m_dist.log_prob(mir) + g_dist.log_prob(gz).sum(-1)
        return logp, s_dist.entropy(), m_dist.entropy(), g_dist.entropy().sum(-1), val

    @torch.no_grad()
    def act(
        self,
        obs: Tensor,
        deterministic: bool = False,
        min_log_std: float = -2.2,
        eps_skill: float = 0.0,
    ) -> tuple[Tensor, Tensor, Tensor]:
        out_dev = obs.device
        dev = self.device
        obs_d = obs.to(dev) if out_dev != dev else obs
        raw, val = self._raw_and_value(obs_d)
        goal_std = exp(self.goal_log_std.clamp(min = min_log_std, max = 0.05))
        if out_dev != dev:
            packed = cat((raw, val.unsqueeze(-1)), dim = -1).to(out_dev)
            raw, val = packed[..., :-1], packed[..., -1]
            goal_std = goal_std.to(out_dev)
        s_dist, m_dist, g_dist = self._build_dists(raw, goal_std, eps_skill = 0. if deterministic else eps_skill)
        if deterministic:
            s_id = s_dist.probs.argmax(dim = -1)
            mir = (m_dist.probs >= 0.5).to(g_dist.mean.dtype)
            gz = g_dist.mean
        else:
            s_id, mir, gz = s_dist.sample(), m_dist.sample(), g_dist.sample()

        logp = s_dist.log_prob(s_id) + m_dist.log_prob(mir) + g_dist.log_prob(gz).sum(-1)
        out = cat((s_id.to(g_dist.mean.dtype).unsqueeze(-1), mir.unsqueeze(-1), gz), dim = -1)
        return out, logp, val


# checkpointing

def save_knot_ckpt(policy: Module, path: Path, *, kind: str, name: str, meta: dict | None = None):
    path.parent.mkdir(parents = True, exist_ok = True)
    payload = dict(state_dict = policy.state_dict(), kind = kind, name = name, meta = default(meta, {}))
    if isinstance(policy, KnotActorCritic):
        payload.update(
            obs_dim = policy.obs_dim,
            act_dim = policy.act_dim,
            hidden = policy.hidden,
            arch = policy.arch,
            hyp_kwargs = policy.hyp_kwargs,
        )
    elif isinstance(policy, HierarchicalComposerPolicy):
        payload.update(
            obs_dim = policy.obs_dim,
            n_skills = policy.n_skills,
            goal_dim = policy.goal_dim,
            hidden = policy.hidden,
            arch = policy.arch,
            hyp_kwargs = policy.hyp_kwargs,
        )
    torch.save(payload, path)


def load_atomic_ckpt(path: Path) -> tuple[KnotActorCritic, dict]:
    raw = torch.load(path, map_location = 'cpu', weights_only = False)
    pol = KnotActorCritic(
        int(raw['obs_dim']),
        int(raw['act_dim']),
        hidden = int(raw.get('hidden', 256)),
        arch = str(raw.get('arch', 'resnorm')),
        hyp_kwargs = raw.get('hyp_kwargs'),
    )
    pol.load_state_dict(raw['state_dict'])
    return pol.eval(), raw


def load_composer_ckpt(path: Path) -> tuple[HierarchicalComposerPolicy, dict]:
    raw = torch.load(path, map_location = 'cpu', weights_only = False)
    pol = HierarchicalComposerPolicy(
        obs_dim = int(raw.get('obs_dim', HI_OBS_DIM)),
        n_skills = int(raw.get('n_skills', len(ATOMIC_SKILLS))),
        goal_dim = int(raw.get('goal_dim', HI_GOAL_DIM)),
        hidden = int(raw.get('hidden', 256)),
        arch = str(raw.get('arch', 'resnorm')),
        hyp_kwargs = raw.get('hyp_kwargs'),
    )
    pol.load_state_dict(raw['state_dict'])
    return pol.eval(), raw


# skill bank & pure semi-MDP composer environment

@dataclass
class KnotSkillBank:
    policies: dict[str, KnotActorCritic] = field(default_factory = dict)

    @classmethod
    def from_dir(cls, ckpt_dir: Path) -> KnotSkillBank:
        bank = cls()
        for name in ATOMIC_SKILLS:
            path = ckpt_dir / f'{name}.pt'
            if path.exists():
                bank.policies[name], _ = load_atomic_ckpt(path)
        return bank

    def has_all_atomic(self) -> bool:
        return all(s in self.policies for s in ATOMIC_SKILLS)

    def get(self, idx_or_name: int | str) -> KnotActorCritic:
        key = ATOMIC_SKILLS[idx_or_name] if isinstance(idx_or_name, int) else idx_or_name
        return self.policies[key]


def decode_manager_goals(goal_z: np.ndarray, origin: np.ndarray | None = None) -> dict[str, np.ndarray]:
    z = np.clip(np.asarray(goal_z, dtype = np.float32), -1., 1.)
    W = z.shape[0]
    ref = origin if exists(origin) else np.tile(np.array([0., 0., Z0_WORK], dtype = np.float32), (W, 1))

    span = np.array([0.064, 0.044, 0.028], dtype = np.float32)
    lo = KNOT_POS_LO + np.array([0.004, 0.004, 0.002], dtype = np.float32)
    hi = KNOT_POS_HI - 0.004

    return dict(
        node_a = np.round((z[:, 0] * 0.5 + 0.5) * (N_NODES - 1)).astype(np.int32),
        node_b = np.round((z[:, 1] * 0.5 + 0.5) * (N_NODES - 1)).astype(np.int32),
        goal_a = np.clip(ref + z[:, 2:5] * span, lo, hi).astype(np.float32),
        goal_b = np.clip(ref + z[:, 5:8] * span, lo, hi).astype(np.float32),
        arm_mode = np.full(W, -1, dtype = np.int32),
        target_turns = (z[:, 8] * 2.0).astype(np.float32),
    )


class BatchedSkillComposerEnv:
    """Pure vectorized Semi-MDP: Manager selects `(skill_id, mirror, goal_z)` with zero overrides."""

    HI_OBS_DIM = HI_OBS_DIM
    HI_ACT_DIM = HI_ACT_DIM

    def __init__(
        self,
        skill_bank: KnotSkillBank,
        *,
        n_envs: int = 128,
        max_macro_steps: int = 16,
        macro_k: int = 8,
        target_topo: str = 'overhand',
        deterministic_low: bool = True,
    ):
        assert skill_bank.has_all_atomic(), f'missing Tier-1 skills: {set(ATOMIC_SKILLS) - set(skill_bank.policies)}'
        self.bank = skill_bank
        self.n_envs = int(n_envs)
        self.max_macro_steps = int(max_macro_steps)
        self.macro_k = int(macro_k)
        self.target_topo = str(target_topo)
        self.deterministic_low = bool(deterministic_low)

        self.env = BimanualKnotEnv(
            n_envs = self.n_envs,
            max_steps = self.max_macro_steps * self.macro_k + 4,
            task = 'compose',
            exact_topo_check = True,
        )
        self.macro_steps = np.zeros(self.n_envs, dtype = np.int32)
        self._last_low_obs = np.zeros((self.n_envs, OBS_DIM), dtype = np.float32)

    def _make_hi_obs(self, low_obs: np.ndarray) -> np.ndarray:
        spec = TOPO_TARGETS.get(self.target_topo, dict(det = 3, crossings = 3, writhe_sign = 0))
        hi = np.zeros((self.n_envs, HI_OBS_DIM), dtype = np.float32)
        hi[:, 0:78] = low_obs[:, 0:78]
        hi[:, 78] = float(spec['det']) / 15.0
        hi[:, 79] = float(spec['crossings']) / 10.0
        hi[:, 80] = float(spec['writhe_sign'])
        hi[:, 81] = self.macro_steps.astype(np.float32) / float(max(self.max_macro_steps, 1))
        return np.clip(np.nan_to_num(hi, nan = 0., posinf = 10., neginf = -10.), -20., 20.)

    def reset_all(self, draw_fn: Callable[[], tuple[int, FilamentResetState]]) -> np.ndarray:
        self._last_low_obs = self.env.reset_all(draw_fn)
        self.macro_steps[:] = 0
        return self._make_hi_obs(self._last_low_obs)

    @torch.no_grad()
    def _query_tier1_batch(self, low_obs: np.ndarray, skill_ids: np.ndarray, mirrors: np.ndarray) -> np.ndarray:
        act14 = np.zeros((low_obs.shape[0], ACT_DIM), dtype = np.float32)
        for sid in range(len(ATOMIC_SKILLS)):
            idxs = np.flatnonzero(skill_ids == sid)
            if len(idxs) == 0:
                continue
            obs_s = low_obs[idxs]
            mir_s = mirrors[idxs] > 0.5
            if np.any(mir_s):
                obs_s = obs_s.copy()
                obs_s[mir_s] = mirror_obs(obs_s[mir_s])
            a_full = self.bank.get(sid).act(torch.from_numpy(obs_s), deterministic = self.deterministic_low)[0].numpy()
            if np.any(mir_s):
                a_full[mir_s] = mirror_action(a_full[mir_s])
            act14[idxs] = a_full
        return act14

    def step(
        self,
        hi_action: np.ndarray,
        draw_fn: Callable[[], tuple[int, FilamentResetState]] | None = None,
        *,
        auto_reset: bool = True,
        on_low_step: Callable[[int, dict], None] | None = None,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[int, bool]]]:
        W = self.n_envs
        skill_ids = np.clip(np.round(hi_action[:, 0]).astype(np.int32), 0, len(ATOMIC_SKILLS) - 1)
        mirrors = (hi_action[:, 1] > 0.5).astype(np.float32)
        goals = decode_manager_goals(hi_action[:, 2:], origin = self.env.work_origin)
        goals['arm_mode'] = np.where(mirrors > 0.5, +1, -1).astype(np.int32)
        self.env.set_goal_commands(skill_id = skill_ids, **goals)

        low_obs = self.env.get_obs()
        ep_won = np.zeros(W, dtype = bool)
        ep_bad = np.zeros(W, dtype = bool)

        for k in range(self.macro_k):
            act14 = self._query_tier1_batch(low_obs, skill_ids, mirrors)
            act14[ep_won | ep_bad] = 0.0
            low_obs, low_rew, _, _ = self.env.step(act14, draw_fn = None, auto_reset = False)

            ep_won |= (low_rew > 0.5)
            pos = self.env.sim.pos
            ok_pos = np.all(np.isfinite(pos), axis = (1, 2)) & (np.max(np.abs(np.nan_to_num(pos, nan = 99.)), axis = (1, 2)) <= 2.0)
            ep_bad |= ~ok_pos
            if np.any(ep_bad):
                low_obs = np.nan_to_num(low_obs, nan = 0., posinf = 10., neginf = -10.)

            if exists(on_low_step):
                sid0 = int(skill_ids[0])
                on_low_step(k, dict(
                    skill_id = sid0,
                    skill_name = ATOMIC_SKILLS[sid0],
                    mirror = bool(mirrors[0] > 0.5),
                    pos = pos[0].copy(),
                    ctrl = self.env.ctrl[0].copy(),
                    grasp = self.env.sim.grasp[0].copy(),
                    won = bool(ep_won[0]),
                ))
            if np.all(ep_won | ep_bad):
                break

        self.macro_steps += 1
        dones = ep_won | (self.macro_steps >= self.max_macro_steps) | ep_bad
        rewards = (ep_won & (~ep_bad)).astype(np.float32)
        done_ids = np.flatnonzero(dones)
        completed = [(int(self.env.slot_idx[i]), bool(rewards[i] > 0.5)) for i in done_ids]

        if auto_reset and len(done_ids) > 0 and exists(draw_fn):
            self.env.reset_indices(done_ids, draw_fn)
            self.macro_steps[done_ids] = 0
            low_obs = self.env.get_obs()

        self._last_low_obs = low_obs
        return self._make_hi_obs(low_obs), rewards, dones, completed

    def verify_post_release(self, world_idx: int = 0, settle_steps: int = 24) -> tuple[KnotAnalysis, int, bool]:
        ka, tunnels = self.env.verify_post_release(world_idx, settle_steps = settle_steps)
        ok = (tunnels == 0) and verify_topo_target(ka, self.target_topo)
        if ok and self.env.dermal_on[world_idx]:
            ok = bool(is_threaded_through_skin_batch(self.env.sim.pos[world_idx], self.env.dermal_xy[world_idx]))
        return ka, tunnels, ok
