"""True bimanual dVRK laparoscopic suturing on deformable skin learned from pure binary sparse reward.

Combines lucidrains' `mujoco_warp` Metal GPU engine (`BatchedEngine` with per-world `set_world_tables`
wound DR + 3D Neo-Hookean `FlexNeDOEngine`), Success-Guided Sampling (`env_ssl_wrapper.SGSSampler`),
and `x-ppo` with zero reward shaping.

Full bimanual surgical stitch throw (`--task bimanual`, default):
  1. Right Large Needle Driver picks up curved CT-1 needle from unbiased wide-DR tabletop pose
     (+-10 mm x, +-14 mm y, +-37 deg yaw, zero gripper pre-alignment, +-5x7 mm per-world wound shift)
  2. Drives curved needle dead-center through Hole 1 -> deep under both dermal bridges -> Hole 2 exit
  3. Left Fenestrated Bipolar Forceps grasps protruding distal needle above Hole 2
  4. Right Driver releases swage while Left Forceps extracts needle cleanly out of the left lip

Usage (SRT-H hierarchical two-skill training + online skill-chaining, 100% binary sparse reward):
    # 1. Skill 1: 7-DoF active Right Driver pickup + Hole 1 -> wound -> Hole 2 (+6 mm exit)
    python train_suture_sgs.py --task thread --updates 420 --native-polish 80 --save-ckpt ckpts/drive.pt
    # 2. Skill 2: 14-DoF bimanual Left Forceps distal clamp + Right release + curved extraction
    python train_suture_sgs.py --task handoff --updates 240 --native-polish 60 --save-ckpt ckpts/handoff.pt
    # 3. Online Skill-Chaining: match Skill 2 to live Skill 1 exit states at tightest 2.4 mm holes
    python train_suture_sgs.py --task handoff --hole-schedule 0.0024 --load-ckpt ckpts/handoff.pt \\
        --chain-from-drive ckpts/drive.pt --updates 150 --lr 2e-4 --save-ckpt ckpts/handoff_chained.pt
    # 4. Evaluate & render composed hierarchical bimanual policy at tightest 2.4 mm holes
    python train_suture_sgs.py --eval-hierarchical --drive-ckpt ckpts/drive.pt \\
        --handoff-ckpt ckpts/handoff_chained.pt --hole-schedule 0.0024 \\
        --video-out assets/suture_sgs.mp4 --webp-out assets/suture_sgs.webp
"""

from __future__ import annotations

import argparse
from functools import partial
import math
from pathlib import Path
import time

from einops import rearrange
import numpy as np
import torch
from torch import Tensor, nn
from torch.distributions import Normal
from torch.nn import LayerNorm, Linear, Module, Parameter, Sequential, SiLU, Tanh

from env_ssl_wrapper import SGSSampler, difficulty_frontier, difficulty_score_fn
from x_mlps_pytorch import HyperbolicMLP
from x_ppo import calc_gae, clipped_value_loss_fn, ppo_actor_loss, spo_actor_loss

from suture_warp import (
    BimanualSutureEnv,
    HOLE_COL_HALF,
    HOLE_SCHEDULE,
    default,
    exists,
    record_native_video,
    sample_reset_state,
)

# policy architectures

class ResNormBlock(Module):
    def __init__(self, dim: int):
        super().__init__()
        self.norm = LayerNorm(dim)
        self.fc = Linear(dim, dim)
        self.act = SiLU()
        nn.init.orthogonal_(self.fc.weight, gain = math.sqrt(2.))
        nn.init.zeros_(self.fc.bias)

    def forward(self, x: Tensor) -> Tensor:
        return x + self.act(self.fc(self.norm(x)))

DEFAULT_HYP_KWARGS: dict = dict(
    depth = 2,
    hyp_mode = 'hyperplane',
    hyp_hybrid = False,
    curvature = 1.0,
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
        return Tanh() if hyp_mode == 'antipodal' else SiLU()
    if name == 'silu':
        return SiLU()
    if name == 'tanh':
        return Tanh()
    if name == 'relu':
        return nn.ReLU()
    raise ValueError(f'unknown activation {name!r}')

def _make_hyperbolic_mlp(
    obs_dim: int,
    hidden: int,
    out_dim: int,
    *,
    out_gain: float,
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
    dims = (obs_dim, *([hidden] * max(int(depth), 1)), out_dim)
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

class ActorCritic(Module):
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        hidden: int = 256,
        arch: str = 'hyperbolic',
        active_slice: tuple[int, int] | None = None,
        hyp_kwargs: dict | None = None,
    ):
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.act_dim = int(act_dim)
        self.hidden = int(hidden)
        self.arch = arch
        self.active_slice = default(active_slice, (0, int(act_dim)))
        self.hyp_kwargs = {**DEFAULT_HYP_KWARGS, **default(hyp_kwargs, {})}

        if arch == 'hyperbolic':
            hk = {k: v for k, v in self.hyp_kwargs.items() if k not in ('actor_out_scale', 'critic_out_scale')}
            self.actor = _make_hyperbolic_mlp(obs_dim, hidden, act_dim, out_gain = self.hyp_kwargs['actor_out_scale'], **hk)
            self.critic = _make_hyperbolic_mlp(obs_dim, hidden, 1, out_gain = self.hyp_kwargs['critic_out_scale'], squeeze_out = True, **hk)
        elif arch == 'resnorm':
            self.actor = Sequential(
                Linear(obs_dim, hidden),
                LayerNorm(hidden),
                SiLU(),
                ResNormBlock(hidden),
                Linear(hidden, act_dim),
            )
            self.critic = Sequential(
                Linear(obs_dim, hidden),
                LayerNorm(hidden),
                SiLU(),
                ResNormBlock(hidden),
                Linear(hidden, 1),
            )
            for seq in (self.actor, self.critic):
                nn.init.orthogonal_(seq[0].weight, gain = math.sqrt(2.))
                nn.init.zeros_(seq[0].bias)
            nn.init.orthogonal_(self.actor[-1].weight, gain = 0.05)
            nn.init.zeros_(self.actor[-1].bias)
            nn.init.orthogonal_(self.critic[-1].weight, gain = 0.25)
            nn.init.zeros_(self.critic[-1].bias)
        else:
            self.actor = Sequential(
                Linear(obs_dim, hidden),
                Tanh(),
                Linear(hidden, hidden),
                Tanh(),
                Linear(hidden, act_dim),
            )
            self.critic = Sequential(
                Linear(obs_dim, hidden),
                Tanh(),
                Linear(hidden, hidden),
                Tanh(),
                Linear(hidden, 1),
            )
            for m in self.modules():
                if isinstance(m, Linear):
                    nn.init.orthogonal_(m.weight, gain = math.sqrt(2.))
                    nn.init.zeros_(m.bias)
            nn.init.orthogonal_(self.actor[-1].weight, gain = 0.05)
            nn.init.orthogonal_(self.critic[-1].weight, gain = 1.)

        self.log_std = Parameter(torch.full((act_dim,), -1.35))

    @property
    def device(self) -> torch.device:
        return self.log_std.device

    def curvature_parameters(self) -> list[Parameter]:
        return [
            p
            for net in (self.actor, self.critic)
            if hasattr(net, 'curvature_parameters')
            for p in net.curvature_parameters()
        ]

    def curvature_summary(self) -> dict[str, float]:
        out: dict[str, float] = {}
        if hasattr(self.actor, 'curvature'):
            out['actor'] = float(self.actor.curvature.detach().mean().item())
        if hasattr(self.critic, 'curvature'):
            out['critic'] = float(self.critic.curvature.detach().mean().item())
        return out

    def _clamped_std(self, min_log_std: float | Tensor) -> Tensor:
        if isinstance(min_log_std, (int, float)):
            return torch.exp(self.log_std.clamp(min = float(min_log_std), max = -1.05))
        min_ls = min_log_std.to(dtype = self.log_std.dtype, device = self.log_std.device)
        return torch.exp(torch.maximum(self.log_std, min_ls).clamp(max = -1.05))

    def dist_and_value(self, obs: Tensor, min_log_std: float | Tensor = -2.5) -> tuple[Normal, Tensor]:
        dev = self.device
        if obs.device != dev:
            obs = obs.to(dev)
        mean = torch.tanh(self.actor(obs))
        std = self._clamped_std(min_log_std).expand_as(mean)
        val = self.critic(obs)
        if val.ndim > obs.ndim - 1:
            val = val.squeeze(-1)
        return Normal(mean, std, validate_args = False), val

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = False, min_log_std: float | Tensor = -2.5) -> tuple[Tensor, Tensor, Tensor]:
        out_dev = obs.device
        dev = self.device
        obs_d = obs.to(dev) if out_dev != dev else obs
        mean = torch.tanh(self.actor(obs_d))
        val = self.critic(obs_d)
        if val.ndim > obs_d.ndim - 1:
            val = val.squeeze(-1)
        if out_dev != dev:
            packed = torch.cat((mean, val.unsqueeze(-1)), dim = -1).to(out_dev)
            mean, val = packed[..., :-1], packed[..., -1]
            std = self._clamped_std(min_log_std).to(out_dev).expand_as(mean)
        else:
            std = self._clamped_std(min_log_std).expand_as(mean)
        dist = Normal(mean, std, validate_args = False)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), val

    def to_env_action(self, act: Tensor, env_act_dim: int = BimanualSutureEnv.ACT_DIM) -> Tensor:
        a0, a1 = self.active_slice
        if a0 == 0 and a1 == env_act_dim and act.shape[-1] == env_act_dim:
            return act
        full = torch.zeros((*act.shape[:-1], env_act_dim), dtype = act.dtype, device = act.device)
        full[..., a0:a1] = act
        return full

class EnvActionAdapter:
    """Presents any ActorCritic (7-DoF single-arm or 14-DoF bimanual) as a 14-DoF env policy."""

    def __init__(self, policy: ActorCritic):
        self.policy = policy

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        act, logp, val = self.policy.act(obs, deterministic = deterministic)
        return self.policy.to_env_action(act), logp, val

class HierarchicalBimanualPolicy:
    """SRT-H hierarchical two-skill composition switching on the Markovian `exited_hole_2` obs bit.

    - Skill 1 (`drive_policy`, 7-DoF active right arm): tabletop pickup -> Hole 1 -> wound -> Hole 2 exit
      (Left Fenestrated Forceps stays cleanly parked at standby with zero flailing).
    - Skill 2 (`handoff_policy`, 14-DoF bimanual): Left Forceps distal clamp -> Right Driver release &
      retract -> Left Forceps curved pull-through extraction out of the left dermal lip.
    """

    def __init__(self, drive_policy: ActorCritic, handoff_policy: ActorCritic):
        self.drive = drive_policy
        self.handoff = handoff_policy

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = True) -> tuple[Tensor, Tensor, Tensor]:
        a_drv, lp_drv, v_drv = self.drive.act(obs, deterministic = deterministic)
        a_hnd, lp_hnd, v_hnd = self.handoff.act(obs, deterministic = deterministic)
        a_drv14 = self.drive.to_env_action(a_drv)
        a_hnd14 = self.handoff.to_env_action(a_hnd)
        exited = obs[..., -2] > 0.5
        act14 = torch.where(exited.unsqueeze(-1), a_hnd14, a_drv14)
        logp = torch.where(exited, lp_hnd, lp_drv)
        val = torch.where(exited, v_hnd, v_drv)
        return act14, logp, val

def save_policy_ckpt(policy: ActorCritic, path: Path, *, task: str):
    path.parent.mkdir(parents = True, exist_ok = True)
    torch.save(dict(
        state_dict = policy.state_dict(),
        obs_dim = policy.obs_dim,
        act_dim = policy.act_dim,
        hidden = policy.hidden,
        arch = policy.arch,
        hyp_kwargs = policy.hyp_kwargs,
        active_slice = policy.active_slice,
        task = task,
    ), path)

def load_policy_ckpt(path: Path, *, default_arch: str = 'resnorm', default_act_dim: int = BimanualSutureEnv.ACT_DIM, default_slice: tuple[int, int] | None = None) -> ActorCritic:
    raw = torch.load(path, map_location = 'cpu', weights_only = False)
    if isinstance(raw, dict) and 'state_dict' in raw:
        policy = ActorCritic(
            obs_dim = int(raw['obs_dim']),
            act_dim = int(raw['act_dim']),
            hidden = int(raw.get('hidden', 256)),
            arch = str(raw.get('arch', default_arch)),
            active_slice = tuple(raw.get('active_slice', (0, int(raw['act_dim'])))),
            hyp_kwargs = raw.get('hyp_kwargs'),
        )
        policy.load_state_dict(raw['state_dict'])
        return policy
    policy = ActorCritic(BimanualSutureEnv.OBS_DIM, default_act_dim, arch = default_arch, active_slice = default_slice)
    policy.load_state_dict(raw)
    return policy

# batched multi-level evaluation with native surgical stage funnel

@torch.no_grad()
def evaluate_policy(
    policy: ActorCritic,
    n_envs: int,
    w_levels: list[float],
    max_steps: int,
    substeps: int,
    hole_half: float = HOLE_COL_HALF,
    task: str = 'bimanual',
    wound_dr: bool = True,
    wide_dr: bool = True,
    seed: int = 777,
    eval_env: BimanualSutureEnv | None = None,
    return_funnel: bool = False,
) -> dict[float, float] | tuple[dict[float, float], dict[str, float]]:
    """Evaluate all difficulty levels in one batched pass (~10x faster than sequential loops)."""
    n_levels = len(w_levels)
    per_level = max(1, n_envs // n_levels)
    total_eval = per_level * n_levels
    env = default(eval_env, BimanualSutureEnv(n_envs = total_eval, max_steps = max_steps, substeps = substeps, hole_half = hole_half, task = task))
    assert env.n_envs == total_eval, f'eval_env has {env.n_envs} envs, expected {total_eval}'

    rngs = [np.random.default_rng(seed + int(round(w * 1000))) for w in w_levels]
    slot = [0]

    def draw():
        i = slot[0]
        slot[0] += 1
        lv = min(i // per_level, n_levels - 1)
        return lv, sample_reset_state(rngs[lv], w = w_levels[lv], task = task, wound_dr = wound_dr, wide_dr = wide_dr)

    obs = env.reset_all(draw)
    finished = np.zeros(total_eval, dtype = bool)
    succeeded = np.zeros(total_eval, dtype = bool)

    # Track per-episode native stage funnel (last level assumed to be w=1.0)
    f_pick = np.zeros(total_eval, dtype = bool)
    f_h1 = np.zeros(total_eval, dtype = bool)
    f_wnd = np.zeros(total_eval, dtype = bool)
    f_ex2 = np.zeros(total_eval, dtype = bool)
    f_hand = np.zeros(total_eval, dtype = bool)

    dummy_rng = np.random.default_rng(seed + 9999)
    dummy_draw = lambda: (0, sample_reset_state(dummy_rng, w = 1., task = task, wound_dr = wound_dr, wide_dr = wide_dr))

    for _ in range(max_steps):
        act, _, _ = policy.act(torch.from_numpy(obs), deterministic = True)
        # Snapshot reached milestones right before auto-reset wipes done worlds
        alive = ~finished
        f_pick[alive] |= env.ep_r_held[alive]
        f_h1[alive] |= env.ep_hole1[alive]
        f_wnd[alive] |= env.ep_wound[alive]
        f_ex2[alive] |= env.ep_exit2[alive]
        f_hand[alive] |= env.ep_handoff[alive]

        obs, rew, dones, _ = env.step(act.numpy(), dummy_draw)
        newly = dones & (~finished)
        succeeded[newly] = rew[newly] > 0.5
        finished |= newly
        if np.all(finished):
            break

    # Capture final milestones on worlds that timed out on the very last step
    f_pick |= env.ep_r_held & (~finished)
    f_h1 |= env.ep_hole1 & (~finished)
    f_wnd |= env.ep_wound & (~finished)
    f_ex2 |= env.ep_exit2 & (~finished)
    f_hand |= env.ep_handoff & (~finished)

    results = {float(w): float(succeeded[k * per_level : (k + 1) * per_level].mean()) for k, w in enumerate(w_levels)}

    if not return_funnel:
        return results

    sl = slice((n_levels - 1) * per_level, total_eval)
    funnel = dict(
        pick = float(f_pick[sl].mean()),
        h1 = float(f_h1[sl].mean()),
        wnd = float(f_wnd[sl].mean()),
        ex2 = float(f_ex2[sl].mean()),
        hand = float(f_hand[sl].mean()),
        goal = float(succeeded[sl].mean()),
    )
    return results, funnel

def run_sanity_check(
    n_envs: int,
    max_steps: int,
    substeps: int,
    hole_half: float = HOLE_COL_HALF,
    task: str = 'bimanual',
    wound_dr: bool = True,
    wide_dr: bool = True,
):
    t0 = time.perf_counter()
    env = BimanualSutureEnv(n_envs = n_envs, max_steps = max_steps, substeps = substeps, hole_half = hole_half, task = task)
    t_build = time.perf_counter() - t0

    rng = np.random.default_rng(123)
    draw = lambda: (0, sample_reset_state(rng, w = 0., task = task, wound_dr = wound_dr, wide_dr = wide_dr))
    obs = env.reset_all(draw)
    assert obs.shape == (n_envs, env.OBS_DIM)

    geo0 = env.geometry(env.qpos, update_progress = False)
    t1 = time.perf_counter()
    hits = np.zeros(n_envs, dtype = bool)

    for _ in range(35):
        rand_act = rng.uniform(-1., 1., (n_envs, env.ACT_DIM)).astype(np.float32)
        _, rew, _, _ = env.step(rand_act, draw)
        hits |= rew > 0.5

    sps = (n_envs * 35 * substeps) / max(time.perf_counter() - t1, 1e-6)
    hold_key = 'l_hold_d' if task in ('bimanual', 'handoff') else 'hold_d'
    print(
        f'[sanity|{task}] hole={hole_half * 1000:.1f}mm build={t_build:.2f}s | '
        f'w=0.0 goal0={geo0["threaded"].mean() * 100:.1f}% {hold_key}={geo0[hold_key].mean() * 1000:.2f}mm | '
        f'35-step hit={hits.mean() * 100:.1f}% | {sps:,.0f} substeps/s'
    )

# cli & sgs + x-ppo training loop

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'True bimanual dVRK deformable-skin suturing via SGS + mujoco_warp Metal GPU.')
    p.add_argument('--task', choices = ['bimanual', 'thread', 'handoff'], default = 'bimanual')
    p.add_argument('--method', choices = ['sgs', 'native'], default = 'sgs')
    p.add_argument('--device', type = str, default = 'auto')
    p.add_argument('--no-fused-kernel', action = 'store_true')
    p.add_argument('--arch', choices = ['hyperbolic', 'resnorm', 'tanh'], default = 'hyperbolic')
    p.add_argument('--hidden', type = int, default = 256)
    p.add_argument('--depth', type = int, default = 2)
    p.add_argument('--hyp-mode', choices = ['hyperplane', 'antipodal'], default = 'hyperplane')
    p.add_argument('--hyp-hybrid', action = argparse.BooleanOptionalAction, default = False)
    p.add_argument('--curvature', type = float, default = 1.0)
    p.add_argument('--fixed-curvature', action = 'store_true')
    p.add_argument('--per-layer-curvature', action = 'store_true')
    p.add_argument('--no-feature-scaling', action = 'store_true')
    p.add_argument('--scaling-alpha', type = float, default = 0.95)
    p.add_argument('--hyp-residual', action = argparse.BooleanOptionalAction, default = True)
    p.add_argument('--hyp-rmsnorm', action = argparse.BooleanOptionalAction, default = True)
    p.add_argument('--hyp-activation', choices = ['auto', 'silu', 'tanh', 'relu'], default = 'auto')
    p.add_argument('--actor-out-scale', type = float, default = 0.5)
    p.add_argument('--critic-out-scale', type = float, default = 1.5)
    p.add_argument('--curv-lr-mult', type = float, default = 2.0)
    p.add_argument('--actor-loss', choices = ['ppo', 'spo'], default = 'ppo')
    p.add_argument('--no-wound-dr', action = 'store_true', help = 'Disable per-world wound translation DR')
    p.add_argument('--no-wide-dr', action = 'store_true', help = 'Disable wide unbiased needle/arm DR')
    p.add_argument('--n-envs', type = int, default = 256)
    p.add_argument('--eval-envs', type = int, default = 240)
    p.add_argument('--updates', type = int, default = 420)
    p.add_argument('--native-polish', type = int, default = 60)
    p.add_argument('--rollout-steps', type = int, default = 64)
    p.add_argument('--max-ep-steps', type = int, default = None)
    p.add_argument('--substeps', type = int, default = 5)
    p.add_argument('--lr', type = float, default = 3e-4)
    p.add_argument('--epochs', type = int, default = 4)
    p.add_argument('--minibatch', type = int, default = 1024)
    p.add_argument('--gamma', type = float, default = 0.99)
    p.add_argument('--lam', type = float, default = 0.95)
    p.add_argument('--clip-eps', type = float, default = 0.2)
    p.add_argument('--ent-coef', type = float, default = 0.0004)
    p.add_argument('--retain-budget', type = float, default = 0.28, help = 'Target probability mass for retention behind SGS frontier')
    p.add_argument('--hole-schedule', type = float, nargs = '+', default = list(HOLE_SCHEDULE))
    p.add_argument('--hole-advance-sr', type = float, default = 0.78)
    p.add_argument('--seed', type = int, default = 42)
    p.add_argument('--log-every', type = int, default = 15)
    p.add_argument('--save-ckpt', type = Path, default = None)
    p.add_argument('--load-ckpt', type = Path, default = None)
    p.add_argument('--eval-hierarchical', action = 'store_true', help = 'Compose --drive-ckpt + --handoff-ckpt on full bimanual task')
    p.add_argument('--drive-ckpt', type = Path, default = None)
    p.add_argument('--handoff-ckpt', type = Path, default = None)
    p.add_argument('--chain-from-drive', type = Path, default = None, help = 'Online Skill-Chaining: fine-tune Skill 2 (handoff) on live exit states harvested from frozen Skill 1')
    p.add_argument('--chain-refresh-every', type = int, default = 20, help = 'Harvest fresh unseen Skill 1 exit states every N updates during skill chaining')
    p.add_argument('--video-out', type = Path, default = None)
    p.add_argument('--webp-out', type = Path, default = None)
    p.add_argument('--video-w', type = float, default = 1.)
    p.add_argument('--video-episodes', type = int, default = 4)
    p.add_argument('--video-seed', type = int, default = 999)
    p.add_argument('--eval-only', action = 'store_true')
    p.add_argument('--sanity-check', action = 'store_true')
    return p.parse_args()

def harvest_drive_exit_states(
    drive_policy: ActorCritic,
    *,
    hole_half: float,
    substeps: int,
    wound_dr: bool,
    wide_dr: bool,
    n_envs: int = 256,
    max_steps: int = 120,
    seed: int = 0,
) -> list[tuple[np.ndarray, np.ndarray, tuple[bool, bool, bool, bool, bool, bool], np.ndarray, np.ndarray]]:
    """Roll out frozen Skill 1 on unseen native episodes and harvest exact dynamical exit states `(qpos, ctrl, flags, wound_off, qvel)`."""
    env_h = BimanualSutureEnv(n_envs = n_envs, max_steps = max_steps, substeps = substeps, hole_half = hole_half, task = 'bimanual')
    drv = EnvActionAdapter(drive_policy)
    rng_h = np.random.default_rng(seed)
    obs_h = env_h.reset_all(lambda: (0, sample_reset_state(rng_h, w = 1., task = 'bimanual', wound_dr = wound_dr, wide_dr = wide_dr)))
    dummy_rng = np.random.default_rng(seed + 7919)
    dummy_draw = lambda: (0, sample_reset_state(dummy_rng, w = 1., task = 'bimanual', wound_dr = wound_dr, wide_dr = wide_dr))

    caught = np.zeros(n_envs, dtype = bool)
    bank: list[tuple[np.ndarray, np.ndarray, tuple[bool, bool, bool, bool, bool, bool], np.ndarray, np.ndarray]] = []

    for _ in range(max_steps):
        act14, _, _ = drv.act(torch.from_numpy(obs_h), deterministic = True)
        obs_h, _, _, _ = env_h.step(act14.numpy(), dummy_draw)
        newly = env_h.exited_hole_2 & (~caught)
        if np.any(newly):
            for i in np.flatnonzero(newly):
                caught[i] = True
                bank.append((
                    env_h.qpos[i].copy(),
                    env_h.ctrl[i].copy(),
                    (True, True, True, True, True, False),
                    env_h.wound_off[i].copy(),
                    env_h.qvel[i].copy(),
                ))
            if np.all(caught):
                break
    return bank

def main():
    args = parse_args()
    # Single-thread CPU PyTorch avoids multi-thread barrier overhead on 256-dim MLPs (~2x faster PPO)
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    wound_dr = not args.no_wound_dr
    wide_dr = not args.no_wide_dr
    max_ep_steps = default(args.max_ep_steps, {'bimanual': 180, 'thread': 130, 'handoff': 95}[args.task])

    hole_schedule = [float(h) for h in args.hole_schedule]
    target_hole = hole_schedule[-1]

    if args.sanity_check:
        for h in hole_schedule:
            run_sanity_check(args.n_envs, max_ep_steps, args.substeps, hole_half = h, task = args.task, wound_dr = wound_dr, wide_dr = wide_dr)
        return

    eval_levels = [0.05, 0.25, 0.50, 0.75, 1.]
    eval_per_level = max(1, args.eval_envs // len(eval_levels))
    eval_n = eval_per_level * len(eval_levels)

    if args.eval_hierarchical:
        assert exists(args.drive_ckpt) and exists(args.handoff_ckpt), '--eval-hierarchical requires --drive-ckpt and --handoff-ckpt'
        drive_pol = load_policy_ckpt(args.drive_ckpt, default_arch = args.arch, default_act_dim = 7, default_slice = (7, 14))
        handoff_pol = load_policy_ckpt(args.handoff_ckpt, default_arch = args.arch, default_act_dim = 14, default_slice = (0, 14))
        hier_pol = HierarchicalBimanualPolicy(drive_pol, handoff_pol)
        ev, funnel = evaluate_policy(
            hier_pol, eval_n, eval_levels, max_ep_steps, args.substeps,
            hole_half = target_hole, task = 'bimanual', wound_dr = wound_dr, wide_dr = wide_dr, return_funnel = True,
        )
        print(f'Eval (hierarchical bimanual, hole={target_hole * 1000:.1f}mm):', ' '.join(f'w{k:.2f}={v * 100:.1f}%' for k, v in ev.items()))
        print(f'Native funnel: pick={funnel["pick"]*100:.1f}% h1={funnel["h1"]*100:.1f}% wnd={funnel["wnd"]*100:.1f}% ex2={funnel["ex2"]*100:.1f}% hand={funnel["hand"]*100:.1f}% goal={funnel["goal"]*100:.1f}%')
        if exists(args.video_out):
            vr = record_native_video(
                hier_pol, args.video_out, max_steps = max_ep_steps, substeps = args.substeps,
                hole_half = target_hole, w = args.video_w, task = 'bimanual',
                wound_dr = wound_dr, wide_dr = wide_dr, n_episodes = args.video_episodes, seed = args.video_seed, webp_path = args.webp_out,
            )
            print(f'Rendered {args.video_out} (video success={vr * 100:.1f}%)')
        return

    device = resolve_device(args.device)
    # Skill 1 (`thread`) trains only the 7 active Right Large Needle Driver DoFs (keeps Left Forceps rock-still in standby!)
    active_slice = (7, 14) if args.task == 'thread' else (0, BimanualSutureEnv.ACT_DIM)
    act_dim = active_slice[1] - active_slice[0]
    hyp_kwargs = dict(
        depth = args.depth,
        hyp_mode = args.hyp_mode,
        hyp_hybrid = args.hyp_hybrid,
        curvature = args.curvature,
        learnable_curvature = not args.fixed_curvature,
        per_layer_curvature = args.per_layer_curvature,
        feature_scaling = not args.no_feature_scaling,
        scaling_alpha = args.scaling_alpha,
        residual = args.hyp_residual,
        use_rmsnorm = args.hyp_rmsnorm,
        activation = args.hyp_activation,
        actor_out_scale = args.actor_out_scale,
        critic_out_scale = args.critic_out_scale,
        use_fused_kernel = not args.no_fused_kernel,
    )
    if exists(args.load_ckpt):
        policy = load_policy_ckpt(args.load_ckpt, default_arch = 'resnorm', default_act_dim = act_dim, default_slice = active_slice)
        active_slice = policy.active_slice
        act_dim = policy.act_dim
    else:
        policy = ActorCritic(
            BimanualSutureEnv.OBS_DIM, act_dim, hidden = args.hidden, arch = args.arch,
            active_slice = active_slice, hyp_kwargs = hyp_kwargs,
        )
    policy = policy.to(device)
    env_policy = EnvActionAdapter(policy)

    if args.eval_only:
        ev, funnel = evaluate_policy(
            env_policy, eval_n, eval_levels, max_ep_steps, args.substeps,
            hole_half = target_hole, task = args.task, wound_dr = wound_dr, wide_dr = wide_dr, return_funnel = True,
        )
        print(f'Eval ({args.task}, hole={target_hole * 1000:.1f}mm):', ' '.join(f'w{k:.2f}={v * 100:.1f}%' for k, v in ev.items()))
        print(f'Native funnel: pick={funnel["pick"]*100:.1f}% h1={funnel["h1"]*100:.1f}% wnd={funnel["wnd"]*100:.1f}% ex2={funnel["ex2"]*100:.1f}% hand={funnel["hand"]*100:.1f}% goal={funnel["goal"]*100:.1f}%')
        if exists(args.video_out):
            vr = record_native_video(
                env_policy, args.video_out, max_steps = max_ep_steps, substeps = args.substeps,
                hole_half = target_hole, w = args.video_w, task = args.task,
                wound_dr = wound_dr, wide_dr = wide_dr, n_episodes = args.video_episodes, seed = args.video_seed, webp_path = args.webp_out,
            )
            print(f'Rendered {args.video_out} (video success={vr * 100:.1f}%)')
        return

    stage = 0
    cur_hole = hole_schedule[stage]
    env = BimanualSutureEnv(n_envs = args.n_envs, max_steps = max_ep_steps, substeps = args.substeps, hole_half = cur_hole, task = args.task)
    eval_env = BimanualSutureEnv(n_envs = eval_n, max_steps = max_ep_steps, substeps = args.substeps, hole_half = cur_hole, task = args.task)

    # Optional Online Skill-Chaining: harvest fresh real Skill 1 exit states for transition-distribution matching
    chain_drive = None
    chain_bank: list = []
    if exists(args.chain_from_drive):
        assert args.task == 'handoff', '--chain-from-drive is for Skill 2 (--task handoff)'
        chain_drive = load_policy_ckpt(args.chain_from_drive, default_arch = args.arch, default_act_dim = 7, default_slice = (7, 14))
        chain_bank = harvest_drive_exit_states(
            chain_drive, hole_half = cur_hole, substeps = args.substeps, wound_dr = wound_dr, wide_dr = wide_dr,
            n_envs = max(args.n_envs, 256), seed = args.seed + 50000,
        )
        print(f'[skill-chain] Harvested {len(chain_bank)} live Skill 1 exit states at hole={cur_hole * 1000:.1f}mm', flush = True)

    difficulties = np.concatenate([np.linspace(0., 0.98, 120), np.ones(20)])
    configs = [partial(sample_reset_state, w = float(w), task = args.task, wound_dr = wound_dr, wide_dr = wide_dr) for w in difficulties]
    native_idx = len(configs) - 1

    tail_mask = difficulties >= 0.999

    def budget_frontier_score_fn(p, counts = None):
        """Frontier SGS with a constant retention probability budget behind f* (prevents frontier starvation at high f*)."""
        p_t = torch.as_tensor(p, dtype = torch.float32)
        f_star = difficulty_frontier(p_t, counts, difficulties, threshold = 0.25, min_count = 2, kernel = 5, fallback = 0.05)
        active = difficulty_score_fn(
            p_t, counts,
            difficulty = difficulties,
            normalize_groups = False,
            retain_weight = 0.0,
            tail_mask = tail_mask,
            tail_gain = 0.015,
            probe_offset = 0.045,
            probe_width = 0.055,
            probe_gain = 0.75,
            envelope_span = 0.18,
            envelope_width = 0.05,
        )
        behind = torch.as_tensor(difficulties <= f_star, dtype = torch.bool)
        if behind.any() and args.retain_budget > 0.:
            active_sum = float(active.sum().item())
            # Adaptively focus retention mass on any behind-frontier rung whose SR dipped (zero forgetting!)
            p_clean = p_t.nan_to_num(0.5).clamp(0., 1.)
            need = torch.where(behind, 0.35 + 1.5 * (1. - p_clean).clamp(min = 0.), 0.)
            need_sum = float(need.sum().item())
            if need_sum > 1e-8 and active_sum > 1e-8:
                scale = (args.retain_budget / max(1. - args.retain_budget, 1e-4)) * active_sum / need_sum
                return active + need * scale
        return active

    def make_sampler(seed_offset: int = 0):
        if args.method != 'sgs' or exists(chain_drive):
            return None
        return SGSSampler(
            configs = configs,
            window = 15,
            eps = 1e-4,          # critical: keeps difficulty_score_fn frontier envelope sharp!
            uniform_prob = 0.02,
            score_fn = budget_frontier_score_fn,
            seed = args.seed + seed_offset,
        )

    sampler = make_sampler()

    def draw_state():
        if exists(chain_drive):
            # 85% live Skill 1 exit states + 15% synthetic exit states (zero forgetting, online distribution matching!)
            if chain_bank and rng.random() < 0.85:
                return native_idx, chain_bank[int(rng.integers(0, len(chain_bank)))]
            return native_idx, sample_reset_state(rng, w = float(rng.uniform(0.75, 1.0)), task = 'handoff', wound_dr = wound_dr, wide_dr = wide_dr)
        if exists(sampler):
            state, idx = sampler.sample()
            return int(idx), state
        return native_idx, sample_reset_state(rng, w = 1., task = args.task, wound_dr = wound_dr, wide_dr = wide_dr)

    if policy.arch in ('resnorm', 'hyperbolic'):
        curv_params = policy.curvature_parameters()
        curv_ids = {id(p) for p in curv_params}
        base_params = [p for p in policy.parameters() if id(p) not in curv_ids]
        groups = [dict(params = base_params, lr = args.lr, weight_decay = 1e-4, lr_mult = 1.0)]
        if curv_params:
            groups.append(dict(params = curv_params, lr = args.lr * args.curv_lr_mult, weight_decay = 0.0, lr_mult = args.curv_lr_mult))
        optimizer = torch.optim.AdamW(groups, eps = 1e-5)
    else:
        optimizer = torch.optim.Adam(policy.parameters(), lr = args.lr, eps = 1e-5)
    obs = env.reset_all(draw_state)

    total_updates = args.updates + (args.native_polish if (args.method == 'sgs' and not exists(chain_drive)) else 0)
    total_env_steps = 0
    best_stage = -1
    best_native = -1.
    polish_start = None
    t_start = time.perf_counter()

    sched_s = ' -> '.join(f'{h * 1000:.1f}mm' for h in hole_schedule)
    print(
        f'[train] task={args.task} method={"chain" if exists(chain_drive) else args.method} arch={args.arch} loss={args.actor_loss} '
        f'dr=(wound:{int(wound_dr)},wide:{int(wide_dr)}) | nv={env.mjm.nv} act={act_dim}/{env.ACT_DIM} obs={env.OBS_DIM} | '
        f'holes=[{sched_s}] | n_envs={args.n_envs} max_ep={max_ep_steps} updates={total_updates}',
        flush = True,
    )

    for upd in range(1, total_updates + 1):
        if exists(chain_drive) and upd > 1 and (upd - 1) % args.chain_refresh_every == 0:
            chain_bank = harvest_drive_exit_states(
                chain_drive, hole_half = cur_hole, substeps = args.substeps, wound_dr = wound_dr, wide_dr = wide_dr,
                n_envs = max(args.n_envs, 256), seed = args.seed + 50000 + upd * 131,
            )

        f_now = (
            difficulty_frontier(sampler.success_rates, sampler.counts, difficulties, threshold = 0.25, min_count = 2, kernel = 5, fallback = 0.05)
            if exists(sampler) else 1.0
        )
        is_final_hole = (stage == len(hole_schedule) - 1)
        # Only enter native polish once on final hole stage and frontier has reached near-native!
        in_polish = (args.method == 'sgs') and (not exists(chain_drive)) and (upd > args.updates) and is_final_hole and (f_now >= 0.80 or exists(polish_start))
        if in_polish and not exists(polish_start):
            polish_start = upd

        # Per-channel adaptive exploration floor: keep jaw channels active until pickup/handoff are learned,
        # while allowing active arm precision channels to tighten in narrower holes and polish
        if in_polish or exists(chain_drive):
            min_ls = -2.2 if exists(chain_drive) else -2.4
        else:
            arm_floor = -1.90 if (stage >= 1 or f_now >= 0.85) else -1.65
            min_ls_vec = torch.full((act_dim,), arm_floor)
            if f_now < 0.85:
                if act_dim == 14:
                    min_ls_vec[6] = -1.40   # left jaw stays active for handoff
                    min_ls_vec[13] = -1.40  # right jaw stays active for release & pickup
                else:
                    min_ls_vec[-1] = -1.40  # active right jaw stays active for pickup
            min_ls = min_ls_vec

        if exists(chain_drive):
            step_draw = draw_state
            cur_lr = args.lr * max(0.20, 1. - 0.80 * (upd - 1) / max(total_updates, 1))
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr * pg.get('lr_mult', 1.0)
            cur_ent = args.ent_coef * 0.5
        elif in_polish:
            def step_draw():
                if rng.random() < 0.80:
                    return native_idx, sample_reset_state(rng, w = 1., task = args.task, wound_dr = wound_dr, wide_dr = wide_dr)
                return draw_state()

            cur_lr = args.lr * max(0.15, 1. - (upd - polish_start) / max(args.native_polish, 1))
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr * pg.get('lr_mult', 1.0)
            cur_ent = args.ent_coef * 0.35
        else:
            step_draw = draw_state
            cur_ent = args.ent_coef

        T, N = args.rollout_steps, args.n_envs
        obs_b = np.zeros((T, N, env.OBS_DIM), dtype = np.float32)
        act_b = np.zeros((T, N, act_dim), dtype = np.float32)
        logp_b = np.zeros((T, N), dtype = np.float32)
        rew_b = np.zeros((T, N), dtype = np.float32)
        done_b = np.zeros((T, N), dtype = np.float32)
        val_b = np.zeros((T, N), dtype = np.float32)

        ep_ok = ep_tot = 0

        for t in range(T):
            obs_b[t] = obs
            act, logp, val = policy.act(torch.from_numpy(obs), min_log_std = min_ls)
            act_b[t], logp_b[t], val_b[t] = act.numpy(), logp.numpy(), val.numpy()
            env_act = policy.to_env_action(act).numpy()

            obs, rew, dones, completed = env.step(env_act, step_draw)
            rew_b[t], done_b[t] = rew, dones.astype(np.float32)
            total_env_steps += N

            if completed:
                ep_tot += len(completed)
                ep_ok += sum(int(ok) for _, ok in completed)
                if exists(sampler):
                    sampler.update([i for i, _ in completed], [float(ok) for _, ok in completed])

        with torch.no_grad():
            _, next_val = policy.dist_and_value(torch.from_numpy(obs), min_log_std = min_ls)

        # Exact finite-horizon GAE: pass BOTH `masks` and `done_masks` so terminal steps
        # never bootstrap V(next_random_reset_episode) and timeout failures cleanly target 0.0!
        vals_t = torch.cat([torch.from_numpy(val_b.T), next_val.detach().cpu()[:, None]], dim = 1)
        mask_t = torch.from_numpy(1. - done_b.T)
        gae = calc_gae(
            rewards = torch.from_numpy(rew_b.T),
            values = vals_t,
            masks = mask_t,
            done_masks = mask_t,
            gamma = args.gamma,
            lam = args.lam,
            use_accelerated = False,
            return_advantages = True,
        )
        returns_t, adv_t = gae.returns, gae.advantages

        b_obs = torch.from_numpy(rearrange(obs_b, 't n d -> (n t) d'))
        b_act = torch.from_numpy(rearrange(act_b, 't n d -> (n t) d'))
        b_old_lp = torch.from_numpy(rearrange(logp_b, 't n -> (n t)'))
        b_old_v = torch.from_numpy(rearrange(val_b, 't n -> (n t)'))
        b_ret = rearrange(returns_t, 'n t -> (n t)')
        b_adv = rearrange(adv_t, 'n t -> (n t)')
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
        if device.type != 'cpu':
            b_obs, b_act, b_old_lp, b_old_v, b_ret, b_adv = (
                b_obs.to(device), b_act.to(device), b_old_lp.to(device),
                b_old_v.to(device), b_ret.to(device), b_adv.to(device),
            )

        actor_loss_fn = spo_actor_loss if args.actor_loss == 'spo' else ppo_actor_loss

        for _ in range(args.epochs):
            perm = torch.randperm(b_obs.shape[0], device = device)
            for s0 in range(0, b_obs.shape[0], args.minibatch):
                mb = perm[s0 : s0 + args.minibatch]
                dist, new_v = policy.dist_and_value(b_obs[mb], min_log_std = min_ls)

                p_loss = actor_loss_fn(dist.log_prob(b_act[mb]).sum(-1), b_old_lp[mb], b_adv[mb], eps_clip = args.clip_eps).mean()
                v_loss = clipped_value_loss_fn(new_v, b_old_v[mb], b_ret[mb], clip = args.clip_eps).mean()
                loss = p_loss + 0.5 * v_loss - cur_ent * dist.entropy().sum(-1).mean()

                optimizer.zero_grad(set_to_none = True)
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        if upd == 1 or upd % args.log_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t_start
            if exists(chain_drive):
                # Evaluate the FULL composed HierarchicalBimanualPolicy end-to-end on native bimanual episodes!
                hier_eval = HierarchicalBimanualPolicy(chain_drive, policy)
                ev, funnel = evaluate_policy(
                    hier_eval, eval_n, [1.], 180, args.substeps,
                    hole_half = cur_hole, task = 'bimanual', wound_dr = wound_dr, wide_dr = wide_dr,
                    seed = 2026, return_funnel = True,
                )
            else:
                ev, funnel = evaluate_policy(
                    env_policy, eval_n, eval_levels, max_ep_steps, args.substeps,
                    hole_half = cur_hole, task = args.task, wound_dr = wound_dr, wide_dr = wide_dr,
                    eval_env = eval_env, return_funnel = True,
                )
            passed = difficulties[np.asarray(sampler.success_rates) >= 0.25] if exists(sampler) else np.array([1.])
            frontier = float(passed.max()) if len(passed) > 0 else 0.

            ev_s = ' '.join(f'w{k:.2f}={v * 100:5.1f}%' for k, v in ev.items())
            fn_s = f'pick={funnel["pick"]*100:4.0f} h1={funnel["h1"]*100:4.0f} ex2={funnel["ex2"]*100:4.0f} hand={funnel["hand"]*100:4.0f}'
            mode = 'CHAIN' if exists(chain_drive) else ('POLISH' if in_polish else args.method.upper())
            curv = policy.curvature_summary()
            curv_s = f' c=({curv["actor"]:.3f},{curv["critic"]:.3f})' if curv else ''
            print(
                f'[{mode:6s}] upd={upd:3d}/{total_updates} hole={cur_hole * 1000:.1f}mm steps={total_env_steps:7d} '
                f'({elapsed:5.1f}s) f*={frontier:.2f} tr={ep_ok / max(ep_tot, 1) * 100:5.1f}% | {ev_s} | {fn_s}{curv_s}',
                flush = True,
            )

            if exists(args.save_ckpt) and (stage > best_stage or (stage == best_stage and ev[1.] >= best_native)):
                best_stage = stage
                best_native = ev[1.]
                save_policy_ckpt(policy, args.save_ckpt, task = args.task)

            if not is_final_hole and ev[1.] >= args.hole_advance_sr:
                stage += 1
                cur_hole = hole_schedule[stage]
                env = BimanualSutureEnv(n_envs = args.n_envs, max_steps = max_ep_steps, substeps = args.substeps, hole_half = cur_hole, task = args.task)
                eval_env = BimanualSutureEnv(n_envs = eval_n, max_steps = max_ep_steps, substeps = args.substeps, hole_half = cur_hole, task = args.task)
                sampler = make_sampler(seed_offset = stage * 100)
                obs = env.reset_all(draw_state)
                print(f'[hole-curriculum] Shrunk hole half-width -> {cur_hole * 1000:.1f}mm (stage {stage + 1}/{len(hole_schedule)})', flush = True)

    if exists(args.save_ckpt) and args.save_ckpt.exists():
        policy = load_policy_ckpt(args.save_ckpt, default_arch = args.arch, default_act_dim = act_dim, default_slice = active_slice)
        env_policy = EnvActionAdapter(policy)

    if exists(args.video_out):
        vr = record_native_video(
            env_policy, args.video_out, max_steps = max_ep_steps, substeps = args.substeps,
            hole_half = cur_hole, w = args.video_w, task = args.task,
            wound_dr = wound_dr, wide_dr = wide_dr, n_episodes = args.video_episodes, webp_path = args.webp_out,
        )
        print(f'[video] Saved {args.video_out} (video success={vr * 100:.1f}%)')

if __name__ == '__main__':
    main()
