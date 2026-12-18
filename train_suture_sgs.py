"""Bimanual dVRK laparoscopic suturing on deformable skin learned from pure binary sparse reward.

Combines lucidrains' `mujoco_warp` Metal GPU engine (`BatchedEngine` + 3D Neo-Hookean `FlexNeDOEngine`),
Success-Guided Sampling (`env_ssl_wrapper.SGSSampler`), and `x-ppo` with zero reward shaping.

Usage:
    python train_suture_sgs.py --updates 420 --native-polish 80 --video-out assets/suture_sgs.mp4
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
from torch.nn import Linear, Module, Parameter, Sequential, Tanh

from env_ssl_wrapper import SGSSampler, difficulty_score_fn
from x_ppo import calc_gae, clipped_value_loss_fn, ppo_actor_loss

from suture_warp import (
    BimanualSutureEnv,
    HOLE_COL_HALF,
    HOLE_SCHEDULE,
    default,
    exists,
    record_native_video,
    sample_reset_state,
)

# policy

class ActorCritic(Module):
    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 256):
        super().__init__()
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
        self.log_std = Parameter(torch.full((act_dim,), -1.15))

        for m in self.modules():
            if isinstance(m, Linear):
                nn.init.orthogonal_(m.weight, gain = math.sqrt(2.))
                nn.init.zeros_(m.bias)

        nn.init.orthogonal_(self.actor[-1].weight, gain = 0.05)
        nn.init.orthogonal_(self.critic[-1].weight, gain = 1.)

    def dist_and_value(self, obs: Tensor, min_log_std: float = -2.5) -> tuple[Normal, Tensor]:
        mean = torch.tanh(self.actor(obs))
        std = torch.exp(self.log_std.clamp(min_log_std, -0.75)).expand_as(mean)
        return Normal(mean, std), self.critic(obs).squeeze(-1)

    @torch.no_grad()
    def act(self, obs: Tensor, deterministic: bool = False, min_log_std: float = -2.5) -> tuple[Tensor, Tensor, Tensor]:
        dist, val = self.dist_and_value(obs, min_log_std = min_log_std)
        action = dist.mean if deterministic else dist.sample()
        return action, dist.log_prob(action).sum(-1), val

# evaluation & sanity check

@torch.no_grad()
def evaluate_policy(
    policy: ActorCritic,
    n_envs: int,
    w_levels: list[float],
    max_steps: int,
    substeps: int,
    hole_half: float = HOLE_COL_HALF,
    seed: int = 777,
    eval_env: BimanualSutureEnv | None = None,
) -> dict[float, float]:
    env = default(eval_env, BimanualSutureEnv(n_envs = n_envs, max_steps = max_steps, substeps = substeps, hole_half = hole_half))
    results: dict[float, float] = {}

    for w in w_levels:
        rng = np.random.default_rng(seed + int(round(w * 1000)))
        draw = lambda _w = w: (0, sample_reset_state(rng, w = _w))
        obs = env.reset_all(draw)

        finished = np.zeros(env.n_envs, dtype = bool)
        succeeded = np.zeros(env.n_envs, dtype = bool)

        for _ in range(max_steps):
            act, _, _ = policy.act(torch.from_numpy(obs), deterministic = True)
            obs, rew, dones, _ = env.step(act.numpy(), draw)
            newly = dones & (~finished)
            succeeded[newly] = rew[newly] > 0.5
            finished |= newly
            if np.all(finished):
                break

        results[float(w)] = float(succeeded.mean())

    return results

def run_sanity_check(n_envs: int, max_steps: int, substeps: int, hole_half: float = HOLE_COL_HALF):
    t0 = time.perf_counter()
    env = BimanualSutureEnv(n_envs = n_envs, max_steps = max_steps, substeps = substeps, hole_half = hole_half)
    t_build = time.perf_counter() - t0

    rng = np.random.default_rng(123)
    draw = lambda: (0, sample_reset_state(rng, w = 0.))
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
    print(f'[sanity] hole={hole_half * 1000:.1f}mm build={t_build:.2f}s | w=0.0 threaded={geo0["threaded"].mean() * 100:.1f}% hold_d={geo0["hold_d"].mean() * 1000:.1f}mm | 35-step hit={hits.mean() * 100:.1f}% | {sps:,.0f} substeps/s')

# cli & sgs + x-ppo training loop

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'Bimanual dVRK deformable-skin suturing via SGS + mujoco_warp Metal GPU.')
    p.add_argument('--method', choices = ['sgs', 'native'], default = 'sgs')
    p.add_argument('--n-envs', type = int, default = 256)
    p.add_argument('--eval-envs', type = int, default = 192)
    p.add_argument('--updates', type = int, default = 420)
    p.add_argument('--native-polish', type = int, default = 80)
    p.add_argument('--rollout-steps', type = int, default = 64)
    p.add_argument('--max-ep-steps', type = int, default = 140)
    p.add_argument('--substeps', type = int, default = 5)
    p.add_argument('--lr', type = float, default = 3e-4)
    p.add_argument('--epochs', type = int, default = 4)
    p.add_argument('--minibatch', type = int, default = 1024)
    p.add_argument('--gamma', type = float, default = 0.99)
    p.add_argument('--lam', type = float, default = 0.95)
    p.add_argument('--clip-eps', type = float, default = 0.2)
    p.add_argument('--ent-coef', type = float, default = 0.002)
    p.add_argument('--hole-schedule', type = float, nargs = '+', default = list(HOLE_SCHEDULE))
    p.add_argument('--hole-advance-sr', type = float, default = 0.78)
    p.add_argument('--seed', type = int, default = 42)
    p.add_argument('--log-every', type = int, default = 20)
    p.add_argument('--save-ckpt', type = Path, default = None)
    p.add_argument('--load-ckpt', type = Path, default = None)
    p.add_argument('--video-out', type = Path, default = None)
    p.add_argument('--webp-out', type = Path, default = None)
    p.add_argument('--video-w', type = float, default = 1.)
    p.add_argument('--eval-only', action = 'store_true')
    p.add_argument('--sanity-check', action = 'store_true')
    return p.parse_args()

def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)

    hole_schedule = [float(h) for h in args.hole_schedule]
    target_hole = hole_schedule[-1]

    if args.sanity_check:
        for h in hole_schedule:
            run_sanity_check(args.n_envs, args.max_ep_steps, args.substeps, hole_half = h)
        return

    policy = ActorCritic(BimanualSutureEnv.OBS_DIM, BimanualSutureEnv.ACT_DIM)
    if exists(args.load_ckpt):
        policy.load_state_dict(torch.load(args.load_ckpt, map_location = 'cpu'))

    eval_levels = [0.05, 0.30, 0.50, 0.75, 1.]

    if args.eval_only:
        ev = evaluate_policy(policy, args.eval_envs, eval_levels, args.max_ep_steps, args.substeps, hole_half = target_hole)
        print(f'Eval (hole={target_hole * 1000:.1f}mm):', ' '.join(f'w{k:.2f}={v * 100:.1f}%' for k, v in ev.items()))
        if exists(args.video_out):
            vr = record_native_video(policy, args.video_out, max_steps = args.max_ep_steps, substeps = args.substeps, hole_half = target_hole, w = args.video_w, webp_path = args.webp_out)
            print(f'Rendered {args.video_out} (video success={vr * 100:.1f}%)')
        return

    stage = 0
    cur_hole = hole_schedule[stage]
    env = BimanualSutureEnv(n_envs = args.n_envs, max_steps = args.max_ep_steps, substeps = args.substeps, hole_half = cur_hole)
    eval_env = BimanualSutureEnv(n_envs = args.eval_envs, max_steps = args.max_ep_steps, substeps = args.substeps, hole_half = cur_hole)

    difficulties = np.concatenate([np.linspace(0., 0.96, 84), np.ones(16)])
    configs = [partial(sample_reset_state, w = float(w)) for w in difficulties]
    native_idx = len(configs) - 1

    def make_sampler(seed_offset: int = 0):
        if args.method != 'sgs':
            return None
        return SGSSampler(
            configs = configs,
            window = 15,
            score_fn = partial(
                difficulty_score_fn,
                difficulty = difficulties,
                normalize_groups = False,
                retain_weight = 0.10,
                tail_mask = (difficulties >= 0.999),
                tail_gain = 0.02,
                probe_offset = 0.04,
                probe_width = 0.05,
                envelope_span = 0.16,
            ),
            seed = args.seed + seed_offset,
        )

    sampler = make_sampler()

    def draw_state():
        if exists(sampler):
            state, idx = sampler.sample()
            return int(idx), state
        return native_idx, sample_reset_state(rng, w = 1.)

    optimizer = torch.optim.Adam(policy.parameters(), lr = args.lr, eps = 1e-5)
    obs = env.reset_all(draw_state)

    total_updates = args.updates + (args.native_polish if args.method == 'sgs' else 0)
    total_env_steps = 0
    best_stage = -1
    best_native = -1.
    t_start = time.perf_counter()

    sched_s = ' -> '.join(f'{h * 1000:.1f}mm' for h in hole_schedule)
    print(f'[train] method={args.method} | bimanual dVRK two-hole (nv={env.mjm.nv}, act={env.ACT_DIM}, obs={env.OBS_DIM}) | holes=[{sched_s}] | n_envs={args.n_envs} | updates={total_updates}', flush = True)

    for upd in range(1, total_updates + 1):
        in_polish = (args.method == 'sgs') and (upd > args.updates)
        # keep exploration floor alive during SGS so dormant channels (e.g. jaw) stay active until needed
        min_ls = -2.5 if in_polish else -1.40

        if in_polish:
            def step_draw():
                if rng.random() < 0.80:
                    return native_idx, sample_reset_state(rng, w = 1.)
                return draw_state()

            cur_lr = args.lr * max(0.15, 1. - (upd - args.updates) / max(args.native_polish, 1))
            for pg in optimizer.param_groups:
                pg['lr'] = cur_lr
            cur_ent = args.ent_coef * 0.35
        else:
            step_draw = draw_state
            cur_ent = args.ent_coef

        T, N = args.rollout_steps, args.n_envs
        obs_b = np.zeros((T, N, env.OBS_DIM), dtype = np.float32)
        act_b = np.zeros((T, N, env.ACT_DIM), dtype = np.float32)
        logp_b = np.zeros((T, N), dtype = np.float32)
        rew_b = np.zeros((T, N), dtype = np.float32)
        done_b = np.zeros((T, N), dtype = np.float32)
        val_b = np.zeros((T, N), dtype = np.float32)

        ep_ok = ep_tot = 0

        for t in range(T):
            obs_b[t] = obs
            act, logp, val = policy.act(torch.from_numpy(obs), min_log_std = min_ls)
            act_b[t], logp_b[t], val_b[t] = act.numpy(), logp.numpy(), val.numpy()

            obs, rew, dones, completed = env.step(act_b[t], step_draw)
            rew_b[t], done_b[t] = rew, dones.astype(np.float32)
            total_env_steps += N

            if completed:
                ep_tot += len(completed)
                ep_ok += sum(int(ok) for _, ok in completed)
                if exists(sampler):
                    sampler.update([i for i, _ in completed], [float(ok) for _, ok in completed])

        with torch.no_grad():
            _, next_val = policy.dist_and_value(torch.from_numpy(obs), min_log_std = min_ls)

        vals_t = torch.cat([torch.from_numpy(val_b.T), next_val[:, None]], dim = 1)
        returns_t = calc_gae(
            rewards = torch.from_numpy(rew_b.T),
            values = vals_t,
            done_masks = torch.from_numpy(1. - done_b.T),
            gamma = args.gamma,
            lam = args.lam,
            use_accelerated = False,
        )
        adv_t = returns_t - vals_t[:, :-1]

        b_obs = torch.from_numpy(rearrange(obs_b, 't n d -> (n t) d'))
        b_act = torch.from_numpy(rearrange(act_b, 't n d -> (n t) d'))
        b_old_lp = torch.from_numpy(rearrange(logp_b, 't n -> (n t)'))
        b_old_v = torch.from_numpy(rearrange(val_b, 't n -> (n t)'))
        b_ret = rearrange(returns_t, 'n t -> (n t)')
        b_adv = rearrange(adv_t, 'n t -> (n t)')
        b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)

        for _ in range(args.epochs):
            perm = torch.randperm(b_obs.shape[0])
            for s0 in range(0, b_obs.shape[0], args.minibatch):
                mb = perm[s0 : s0 + args.minibatch]
                dist, new_v = policy.dist_and_value(b_obs[mb], min_log_std = min_ls)

                p_loss = ppo_actor_loss(dist.log_prob(b_act[mb]).sum(-1), b_old_lp[mb], b_adv[mb], eps_clip = args.clip_eps).mean()
                v_loss = clipped_value_loss_fn(new_v, b_old_v[mb], b_ret[mb], clip = args.clip_eps).mean()
                loss = p_loss + 0.5 * v_loss - cur_ent * dist.entropy().sum(-1).mean()

                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
                optimizer.step()

        if upd == 1 or upd % args.log_every == 0 or upd == total_updates:
            elapsed = time.perf_counter() - t_start
            ev = evaluate_policy(policy, args.eval_envs, eval_levels, args.max_ep_steps, args.substeps, eval_env = eval_env)
            passed = difficulties[np.asarray(sampler.success_rates) >= 0.25] if exists(sampler) else np.array([1.])
            frontier = float(passed.max()) if len(passed) > 0 else 0.

            ev_s = ' '.join(f'w{k:.2f}={v * 100:5.1f}%' for k, v in ev.items())
            mode = 'POLISH' if in_polish else args.method.upper()
            print(f'[{mode:6s}] upd={upd:3d}/{total_updates} hole={cur_hole * 1000:.1f}mm steps={total_env_steps:7d} ({elapsed:5.1f}s) frontier={frontier:.2f} train={ep_ok / max(ep_tot, 1) * 100:5.1f}% | {ev_s}', flush = True)

            is_final_hole = (stage == len(hole_schedule) - 1)
            if exists(args.save_ckpt) and (stage > best_stage or (stage == best_stage and ev[1.] >= best_native)):
                best_stage = stage
                best_native = ev[1.]
                args.save_ckpt.parent.mkdir(parents = True, exist_ok = True)
                torch.save(policy.state_dict(), args.save_ckpt)

            # shrink holes to next curriculum stage once native success clears threshold
            if not is_final_hole and ev[1.] >= args.hole_advance_sr:
                stage += 1
                cur_hole = hole_schedule[stage]
                env = BimanualSutureEnv(n_envs = args.n_envs, max_steps = args.max_ep_steps, substeps = args.substeps, hole_half = cur_hole)
                eval_env = BimanualSutureEnv(n_envs = args.eval_envs, max_steps = args.max_ep_steps, substeps = args.substeps, hole_half = cur_hole)
                sampler = make_sampler(seed_offset = stage * 100)
                obs = env.reset_all(draw_state)
                print(f'[hole-curriculum] Shrunk hole half-width -> {cur_hole * 1000:.1f}mm (stage {stage + 1}/{len(hole_schedule)})', flush = True)

    if exists(args.save_ckpt) and args.save_ckpt.exists():
        policy.load_state_dict(torch.load(args.save_ckpt, map_location = 'cpu'))

    if exists(args.video_out):
        vr = record_native_video(policy, args.video_out, max_steps = args.max_ep_steps, substeps = args.substeps, hole_half = cur_hole, w = args.video_w, webp_path = args.webp_out)
        print(f'[video] Saved {args.video_out} (video success={vr * 100:.1f}%)')

if __name__ == '__main__':
    main()
