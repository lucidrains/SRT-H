from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
import time

from einops import rearrange
import numpy as np
import torch
from torch import nn

from env_ssl_wrapper import SGSSampler, difficulty_frontier, difficulty_score_fn
from x_ppo import calc_gae, clipped_value_loss_fn, ppo_actor_loss

from suture_warp.assets import default, exists
from suture_warp.knot_composer import (
    HI_ACT_DIM,
    HI_OBS_DIM,
    BatchedSkillComposerEnv,
    HierarchicalComposerPolicy,
    KnotActorCritic,
    KnotSkillBank,
    load_atomic_ckpt,
    load_composer_ckpt,
    resolve_device,
    save_knot_ckpt,
)
from suture_warp.knot_env import (
    ACT_DIM,
    ATOMIC_SKILLS,
    OBS_DIM,
    TOPO_TARGETS,
    BimanualKnotEnv,
    sample_atomic_reset_state,
    sample_compose_reset_state,
)

# constants

EVAL_LEVELS = [0.05, 0.25, 0.50, 0.75, 1.0]
DEFAULT_T1_STEPS = dict(grasp_reach = 65, wind = 95, thread_through = 75, tension_lock = 65, skin_stitch = 160)

# sgs & ppo helpers

def make_budget_frontier_score_fn(difficulties: np.ndarray, retain_budget: float = 0.28):
    tail_mask = difficulties >= 0.999

    def score_fn(p, counts = None):
        p_t = torch.as_tensor(p, dtype = torch.float32)
        f_star = difficulty_frontier(
            p_t, counts, difficulties, threshold = 0.25, min_count = 6, kernel = 5, fallback = 0.05,
        )
        active = difficulty_score_fn(
            p_t, counts, difficulty = difficulties, normalize_groups = False, retain_weight = 0.0,
            tail_mask = tail_mask, tail_gain = 0.015, probe_offset = 0.045, probe_width = 0.055,
            probe_gain = 0.75, envelope_span = 0.18, envelope_width = 0.05,
        )
        behind = torch.as_tensor(difficulties <= f_star, dtype = torch.bool)
        if behind.any() and retain_budget > 0.:
            active_sum = float(active.sum().item())
            need = torch.where(behind, 0.35 + 1.5 * (1. - p_t.nan_to_num(0.5).clamp(0., 1.)), 0.)
            need_sum = float(need.sum().item())
            if need_sum > 1e-8 and active_sum > 1e-8:
                return active + need * ((retain_budget / max(1. - retain_budget, 1e-4)) * active_sum / need_sum)
        return active

    return score_fn


def _make_curriculum(method: str, reset_fn, rng: np.random.Generator, retain_budget: float, seed: int):
    diffs = np.concatenate([np.linspace(0., 0.98, 100), np.ones(16)])
    native_idx = len(diffs) - 1
    sampler = None
    if method == 'sgs':
        configs = [partial(reset_fn, w = float(w)) for w in diffs]
        sampler = SGSSampler(
            configs = configs, window = 15, eps = 1e-4, uniform_prob = 0.02,
            score_fn = make_budget_frontier_score_fn(diffs, retain_budget), seed = seed,
        )

    def draw_state():
        if exists(sampler):
            st, idx = sampler.sample()
            return int(idx), st
        return native_idx, reset_fn(rng, w = 1.)

    return diffs, native_idx, sampler, draw_state


def _frontier(sampler: SGSSampler | None, diffs: np.ndarray) -> tuple[float, float]:
    if not exists(sampler):
        return 1.0, 1.0
    f_smooth = difficulty_frontier(
        sampler.success_rates, sampler.counts, diffs,
        threshold = 0.25, min_count = 6, kernel = 5, fallback = 0.05,
    )
    passed = diffs[np.asarray(sampler.success_rates) >= 0.25]
    raw = float(passed.max()) if len(passed) > 0 else 0.0
    return max(f_smooth, max(raw, 0.05)), raw


def _stage_updates(total_updates: int) -> set[int]:
    return {1, max(2, total_updates // 4), max(3, total_updates // 2), max(4, (3 * total_updates) // 4), total_updates}


def _flatten_gae(obs_b, act_b, logp_b, rew_b, done_b, val_b, next_val, gamma: float, lam: float, device: torch.device | None = None):
    mask_t = torch.from_numpy(1. - done_b.T)
    next_val_cpu = next_val.detach().cpu()
    gae = calc_gae(
        rewards = torch.from_numpy(rew_b.T),
        values = torch.cat([torch.from_numpy(val_b.T), next_val_cpu[:, None]], dim = 1),
        masks = mask_t, done_masks = mask_t, gamma = gamma, lam = lam,
        use_accelerated = False, return_advantages = True,
    )
    b_adv = rearrange(gae.advantages, 'n t -> (n t)')
    b_adv = (b_adv - b_adv.mean()) / (b_adv.std() + 1e-8)
    tensors = (
        torch.from_numpy(rearrange(obs_b, 't n d -> (n t) d')),
        torch.from_numpy(rearrange(act_b, 't n d -> (n t) d')),
        torch.from_numpy(rearrange(logp_b, 't n -> (n t)')),
        torch.from_numpy(rearrange(val_b, 't n -> (n t)')),
        rearrange(gae.returns, 'n t -> (n t)'),
        b_adv,
    )
    if exists(device) and device.type != 'cpu':
        return tuple(t.to(device) for t in tensors)
    return tensors


def _ppo_step(optimizer: torch.optim.Optimizer, policy: nn.Module, loss: torch.Tensor):
    optimizer.zero_grad(set_to_none = True)
    loss.backward()
    nn.utils.clip_grad_norm_(policy.parameters(), 0.5)
    optimizer.step()


def _hyp_kwargs_from_args(args: argparse.Namespace) -> dict:
    # Tier-1 continuous control thrives with full Lorentz+lorentz_lerp (c0=1.0);
    # Tier-2 discrete+continuous manager avoids logit curvature collapse with hybrid trunk (c0=0.25).
    default_hybrid = args.tier == 2
    default_curv = 0.25 if default_hybrid else 1.0
    return dict(
        depth = args.depth,
        hyp_mode = args.hyp_mode,
        hyp_hybrid = default(args.hyp_hybrid, default_hybrid),
        curvature = default(args.curvature, default_curv),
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


def _build_optimizer(policy: nn.Module, lr: float, weight_decay: float = 1e-4, curv_lr_mult: float = 5.0) -> torch.optim.AdamW:
    curv_params = policy.curvature_parameters() if hasattr(policy, 'curvature_parameters') else []
    curv_ids = {id(p) for p in curv_params}
    base_params = [p for p in policy.parameters() if id(p) not in curv_ids]
    groups = [dict(params = base_params, lr = lr, weight_decay = weight_decay, lr_mult = 1.0)]
    if curv_params:
        groups.append(dict(params = curv_params, lr = lr * curv_lr_mult, weight_decay = 0.0, lr_mult = curv_lr_mult))
    return torch.optim.AdamW(groups, eps = 1e-5)


def _curv_tag(policy: nn.Module) -> str:
    curv = policy.curvature_summary() if hasattr(policy, 'curvature_summary') else {}
    return f' c=({curv["actor"]:.3f},{curv["critic"]:.3f})' if curv else ''


def _make_eval_drawer(reset_fn, w_levels: list[float], per_lv: int, seed: int):
    rngs = [np.random.default_rng(seed + int(round(w * 1000))) for w in w_levels]
    dummy_rng = np.random.default_rng(seed + 9999)
    slot = [0]

    def draw():
        i = slot[0]
        slot[0] += 1
        lv = min(i // per_lv, len(w_levels) - 1)
        return lv, reset_fn(rngs[lv], w = w_levels[lv])

    dummy = lambda: (0, reset_fn(dummy_rng, w = 1.))
    return draw, dummy


# evaluation

@torch.no_grad()
def evaluate_tier1(
    policy: KnotActorCritic,
    *,
    skill: str,
    w_levels: list[float],
    n_envs: int,
    max_steps: int,
    dr: bool = True,
    seed: int = 777,
    eval_env: BimanualKnotEnv | None = None,
) -> dict[float, float]:
    per_lv = max(1, n_envs // len(w_levels))
    total = per_lv * len(w_levels)
    env = default(eval_env, BimanualKnotEnv(n_envs = total, max_steps = max_steps, task = skill))
    draw, dummy = _make_eval_drawer(partial(sample_atomic_reset_state, skill = skill, dr = dr), w_levels, per_lv, seed)

    obs = env.reset_all(draw)
    finished, succeeded = np.zeros(total, dtype = bool), np.zeros(total, dtype = bool)
    for _ in range(max_steps):
        act = policy.act(torch.from_numpy(obs), deterministic = True)[0].numpy()
        obs, rew, dones, _ = env.step(act, dummy)
        newly = dones & (~finished)
        succeeded[newly] = rew[newly] > 0.5
        finished |= newly
        if np.all(finished):
            break
    return {float(w): float(succeeded[k * per_lv : (k + 1) * per_lv].mean()) for k, w in enumerate(w_levels)}


@torch.no_grad()
def evaluate_composer(
    manager: HierarchicalComposerPolicy,
    skill_bank: KnotSkillBank,
    *,
    target_topo: str,
    w_levels: list[float],
    n_envs: int,
    max_macro_steps: int,
    macro_k: int,
    dr: bool = True,
    seed: int = 777,
    eval_env: BatchedSkillComposerEnv | None = None,
) -> tuple[dict[float, float], np.ndarray, float]:
    per_lv = max(1, n_envs // len(w_levels))
    total = per_lv * len(w_levels)
    cenv = default(eval_env, BatchedSkillComposerEnv(
        skill_bank, n_envs = total, max_macro_steps = max_macro_steps,
        macro_k = macro_k, target_topo = target_topo, deterministic_low = True,
    ))
    draw, dummy = _make_eval_drawer(partial(sample_compose_reset_state, target_topo = target_topo, dr = dr), w_levels, per_lv, seed)

    hi_obs = cenv.reset_all(draw)
    finished, succeeded = np.zeros(total, dtype = bool), np.zeros(total, dtype = bool)
    hist, mir_hits, mir_tot = np.zeros(len(ATOMIC_SKILLS), dtype = np.int64), 0, 0

    for _ in range(max_macro_steps):
        ha_np = manager.act(torch.from_numpy(hi_obs), deterministic = True)[0].numpy()
        alive = ~finished
        if np.any(alive):
            for s in np.clip(np.round(ha_np[alive, 0]).astype(np.int32), 0, len(ATOMIC_SKILLS) - 1):
                hist[s] += 1
            mir_hits += int(np.sum(ha_np[alive, 1] > 0.5))
            mir_tot += int(np.sum(alive))
        hi_obs, rew, dones, _ = cenv.step(ha_np, dummy)
        newly = dones & (~finished)
        succeeded[newly] = rew[newly] > 0.5
        finished |= newly
        if np.all(finished):
            break
    res = {float(w): float(succeeded[k * per_lv : (k + 1) * per_lv].mean()) for k, w in enumerate(w_levels)}
    return res, hist / max(int(hist.sum()), 1), mir_hits / max(mir_tot, 1)


@torch.no_grad()
def evaluate_composer_post_release(
    manager: HierarchicalComposerPolicy,
    skill_bank: KnotSkillBank,
    *,
    target_topo: str,
    n_episodes: int = 24,
    max_macro_steps: int = 16,
    macro_k: int = 8,
    w: float = 1.0,
    dr: bool = True,
    seed: int = 2026,
) -> dict[str, float]:
    cenv = BatchedSkillComposerEnv(
        skill_bank, n_envs = 1, max_macro_steps = max_macro_steps,
        macro_k = macro_k, target_topo = target_topo, deterministic_low = True,
    )
    rng = np.random.default_rng(seed)
    cinch_ok = rel_ok = zero_tun = 0
    for _ in range(n_episodes):
        hi_obs = cenv.reset_all(lambda: (0, sample_compose_reset_state(rng, w = w, target_topo = target_topo, dr = dr)))
        won = False
        for _ in range(max_macro_steps):
            hi_act = manager.act(torch.from_numpy(hi_obs), deterministic = True)[0]
            hi_obs, rew, dones, _ = cenv.step(hi_act.numpy(), draw_fn = None, auto_reset = False)
            if rew[0] > 0.5 or dones[0]:
                won = bool(rew[0] > 0.5)
                break
        cinch_ok += int(won)
        _, tun, ok_r = cenv.verify_post_release(0, settle_steps = 24)
        rel_ok += int(ok_r)
        zero_tun += int(tun == 0)
    denom = max(n_episodes, 1)
    return dict(cinch_sr = cinch_ok / denom, release_sr = rel_ok / denom, zero_tunnel = zero_tun / denom)


# training loops

def train_tier1(args: argparse.Namespace):
    rng, dr = np.random.default_rng(args.seed), not args.no_dr
    device = resolve_device(args.device)
    max_ep = default(args.max_ep_steps, DEFAULT_T1_STEPS[args.skill])
    hyp_kwargs = _hyp_kwargs_from_args(args)
    policy = (
        load_atomic_ckpt(args.load_ckpt)[0]
        if exists(args.load_ckpt)
        else KnotActorCritic(OBS_DIM, ACT_DIM, hidden = args.hidden, arch = args.arch, hyp_kwargs = hyp_kwargs)
    ).to(device)

    eval_n = max(1, args.eval_envs // len(EVAL_LEVELS)) * len(EVAL_LEVELS)
    if args.eval_only:
        ev = evaluate_tier1(policy, skill = args.skill, w_levels = EVAL_LEVELS, n_envs = eval_n, max_steps = max_ep, dr = dr)
        print(f'[eval|T1|{args.skill}] ' + ' '.join(f'w{k:.2f}={v * 100:5.1f}%' for k, v in ev.items()) + _curv_tag(policy))
        return

    env = BimanualKnotEnv(n_envs = args.n_envs, max_steps = max_ep, task = args.skill)
    eval_env = BimanualKnotEnv(n_envs = eval_n, max_steps = max_ep, task = args.skill)
    reset_fn = partial(sample_atomic_reset_state, skill = args.skill, dr = dr)
    diffs, native_idx, sampler, draw_state = _make_curriculum(args.method, reset_fn, rng, args.retain_budget, args.seed)

    optimizer = _build_optimizer(policy, lr = args.lr, curv_lr_mult = args.curv_lr_mult)
    obs = env.reset_all(draw_state)
    total_updates = args.updates + (args.native_polish if args.method == 'sgs' else 0)
    stage_upds = _stage_updates(total_updates)
    total_steps, best_native, polish_start, t0 = 0, -1., None, time.perf_counter()
    arch_desc = f'{policy.arch}:{policy.hyp_kwargs["hyp_mode"]}{"+hyb" if policy.hyp_kwargs["hyp_hybrid"] else ""}' if policy.arch == 'hyperbolic' else policy.arch
    fused_tag = '+fused' if (policy.arch == 'hyperbolic' and not args.no_fused_kernel and device.type in ('mps', 'cuda')) else ''
    print(
        f'[train|T1|{args.skill}] method={args.method} arch={arch_desc} dev={device.type}{fused_tag} h={args.hidden} act={ACT_DIM} obs={OBS_DIM} '
        f'n_envs={args.n_envs} max_ep={max_ep} updates={total_updates}{_curv_tag(policy)}',
        flush = True,
    )

    for upd in range(1, total_updates + 1):
        f_now, f_raw = _frontier(sampler, diffs)
        in_polish = (args.method == 'sgs') and (upd > args.updates) and (f_now >= 0.90 or exists(polish_start))
        if in_polish and not exists(polish_start):
            polish_start = upd
        if in_polish:
            min_ls, cur_ent = -2.35, args.ent_coef * 0.35
            lr_now = args.lr * max(0.15, 1. - (upd - polish_start) / max(args.native_polish, 1))
            for pg in optimizer.param_groups:
                pg['lr'] = lr_now * pg.get('lr_mult', 1.0)
            step_draw = lambda: (native_idx, reset_fn(rng, w = 1.)) if rng.random() < 0.80 else draw_state()
        else:
            min_ls = -1.85 if f_now >= 0.82 else -1.55
            cur_ent, step_draw = args.ent_coef, draw_state

        T, N = args.rollout_steps, args.n_envs
        obs_b, act_b = np.zeros((T, N, OBS_DIM), np.float32), np.zeros((T, N, ACT_DIM), np.float32)
        logp_b, rew_b, done_b, val_b = [np.zeros((T, N), np.float32) for _ in range(4)]
        ep_ok = ep_tot = 0

        for t in range(T):
            obs_b[t] = obs
            act, logp, val = policy.act(torch.from_numpy(obs), min_log_std = min_ls)
            act_b[t], logp_b[t], val_b[t] = act.numpy(), logp.numpy(), val.numpy()
            obs, rew, dones, completed = env.step(act.numpy(), step_draw)
            rew_b[t], done_b[t] = rew, dones.astype(np.float32)
            total_steps += N
            if completed:
                ep_tot += len(completed)
                ep_ok += sum(int(ok) for _, ok in completed)
                if exists(sampler):
                    sampler.update([i for i, _ in completed], [float(ok) for _, ok in completed])

        with torch.no_grad():
            _, next_val = policy.dist_and_value(torch.from_numpy(obs), min_log_std = min_ls)
        b_obs, b_act, b_old_lp, b_old_v, b_ret, b_adv = _flatten_gae(
            obs_b, act_b, logp_b, rew_b, done_b, val_b, next_val, args.gamma, args.lam, device = device,
        )

        for _ in range(args.epochs):
            perm = torch.randperm(b_obs.shape[0], device = device)
            for s0 in range(0, b_obs.shape[0], args.minibatch):
                mb = perm[s0 : s0 + args.minibatch]
                dist, new_v = policy.dist_and_value(b_obs[mb], min_log_std = min_ls)
                act_loss = ppo_actor_loss(dist.log_prob(b_act[mb]).sum(-1), b_old_lp[mb], b_adv[mb], eps_clip = args.clip_eps).mean()
                val_loss = clipped_value_loss_fn(new_v, b_old_v[mb], b_ret[mb], clip = args.clip_eps).mean()
                _ppo_step(optimizer, policy, act_loss + 0.5 * val_loss - cur_ent * dist.entropy().sum(-1).mean())

        if upd == 1 or upd % args.log_every == 0 or upd == total_updates or upd in stage_upds:
            ev = evaluate_tier1(
                policy, skill = args.skill, w_levels = EVAL_LEVELS,
                n_envs = eval_n, max_steps = max_ep, dr = dr, eval_env = eval_env,
            )
            ev_s = ' '.join(f'w{k:.2f}={v * 100:5.1f}%' for k, v in ev.items())
            mode = 'POLISH' if in_polish else args.method.upper()
            print(
                f'[T1|{args.skill:14s}|{mode:6s}] upd={upd:3d}/{total_updates} steps={total_steps:7d} '
                f'({time.perf_counter() - t0:5.1f}s) f*={f_raw:.2f} tr={ep_ok / max(ep_tot, 1) * 100:5.1f}% | '
                f'{ev_s}{_curv_tag(policy)}',
                flush = True,
            )
            if exists(args.save_ckpt) and ev[1.0] >= best_native:
                best_native = ev[1.0]
                save_knot_ckpt(policy, args.save_ckpt, kind = 'atomic', name = args.skill, meta = dict(eval = ev, upd = upd))
            if exists(args.save_stages_dir) and upd in stage_upds:
                save_knot_ckpt(
                    policy, args.save_stages_dir / f'{args.skill}_upd{upd:03d}.pt',
                    kind = 'atomic', name = args.skill, meta = dict(eval = ev, upd = upd, f_raw = f_raw),
                )


def train_tier2_composer(args: argparse.Namespace):
    rng, dr = np.random.default_rng(args.seed), not args.no_dr
    device = resolve_device(args.device)
    bank = KnotSkillBank.from_dir(args.skill_dir)
    assert bank.has_all_atomic(), f'missing Tier-1 checkpoints in {args.skill_dir} (found {sorted(bank.policies)})'
    hyp_kwargs = _hyp_kwargs_from_args(args)
    manager = (
        load_composer_ckpt(args.load_ckpt)[0]
        if exists(args.load_ckpt)
        else HierarchicalComposerPolicy(
            HI_OBS_DIM, len(ATOMIC_SKILLS), hidden = args.hidden, arch = args.arch, hyp_kwargs = hyp_kwargs,
        )
    ).to(device)

    eval_n = max(1, args.eval_envs // len(EVAL_LEVELS)) * len(EVAL_LEVELS)
    if args.eval_only:
        ev, hist, mir = evaluate_composer(
            manager, bank, target_topo = args.target, w_levels = EVAL_LEVELS,
            n_envs = eval_n, max_macro_steps = args.max_macro_steps, macro_k = args.macro_k, dr = dr,
        )
        post = evaluate_composer_post_release(
            manager, bank, target_topo = args.target, n_episodes = 24,
            max_macro_steps = args.max_macro_steps, macro_k = args.macro_k, w = 1., dr = dr,
        )
        ev_s = ' '.join(f'w{k:.2f}={v * 100:5.1f}%' for k, v in ev.items())
        h_s = ' '.join(f'{s[:4]}={hist[i] * 100:4.1f}%' for i, s in enumerate(ATOMIC_SKILLS))
        print(f'[eval|T2|{args.target}] {ev_s} | skills=[{h_s}] mir={mir * 100:.0f}%')
        print(
            f'[post-release|w=1.0] cinch={post["cinch_sr"] * 100:.1f}% '
            f'locked_release={post["release_sr"] * 100:.1f}% zero_tunnel={post["zero_tunnel"] * 100:.1f}%'
        )
        if exists(args.video_out):
            from suture_warp.knot_render import record_composer_video
            sr_v = record_composer_video(
                manager, bank, args.video_out, target_topo = args.target,
                max_macro_steps = args.max_macro_steps, macro_k = args.macro_k,
                w = 1., n_episodes = 3, webp_path = args.webp_out, dr = dr,
            )
            print(f'[video] saved {args.video_out} (post-release SR={sr_v * 100:.1f}%)')
        return

    cenv = BatchedSkillComposerEnv(
        bank, n_envs = args.n_envs, max_macro_steps = args.max_macro_steps,
        macro_k = args.macro_k, target_topo = args.target, deterministic_low = True,
    )
    eval_cenv = BatchedSkillComposerEnv(
        bank, n_envs = eval_n, max_macro_steps = args.max_macro_steps,
        macro_k = args.macro_k, target_topo = args.target, deterministic_low = True,
    )
    reset_fn = partial(sample_compose_reset_state, target_topo = args.target, dr = dr)
    diffs, native_idx, sampler, draw_state = _make_curriculum(args.method, reset_fn, rng, args.retain_budget, args.seed)

    optimizer = _build_optimizer(manager, lr = args.lr, curv_lr_mult = args.curv_lr_mult)
    hi_obs = cenv.reset_all(draw_state)
    total_updates = args.updates + (args.native_polish if args.method == 'sgs' else 0)
    stage_upds = _stage_updates(total_updates)
    total_macro, best_native, polish_start, t0 = 0, -1., None, time.perf_counter()
    arch_desc = f'{manager.arch}:{manager.hyp_kwargs["hyp_mode"]}{"+hyb" if manager.hyp_kwargs["hyp_hybrid"] else ""}' if manager.arch == 'hyperbolic' else manager.arch
    fused_tag = '+fused' if (manager.arch == 'hyperbolic' and not args.no_fused_kernel and device.type in ('mps', 'cuda')) else ''
    print(
        f'[train|T2|compose:{args.target}] method={args.method} arch={arch_desc} dev={device.type}{fused_tag} h={args.hidden} macro_k={args.macro_k} '
        f'max_macro={args.max_macro_steps} n_envs={args.n_envs} updates={total_updates}{_curv_tag(manager)}',
        flush = True,
    )

    for upd in range(1, total_updates + 1):
        f_now, f_raw = _frontier(sampler, diffs)
        in_polish = (args.method == 'sgs') and (upd > args.updates) and (f_now >= 0.90 or exists(polish_start))
        if in_polish and not exists(polish_start):
            polish_start = upd
        if in_polish:
            min_ls, cur_eps = -2.0, 0.02
            lr_now = args.lr * max(0.20, 1. - (upd - polish_start) / max(args.native_polish, 1))
            for pg in optimizer.param_groups:
                pg['lr'] = lr_now * pg.get('lr_mult', 1.0)
            s_ec, m_ec, g_ec = args.hi_ent_coef * 0.8, args.hi_ent_coef * 0.25, args.hi_ent_coef * 0.1
            step_draw = lambda: (native_idx, reset_fn(rng, w = 1.)) if rng.random() < 0.80 else draw_state()
        else:
            min_ls = -1.5
            s_ec, m_ec, g_ec = args.hi_ent_coef * 2.0, args.hi_ent_coef * 0.5, args.hi_ent_coef * 0.25
            cur_eps, step_draw = (0.06 if f_now < 0.88 else 0.03), draw_state

        T, N = args.hi_rollout_steps, args.n_envs
        obs_b, act_b = np.zeros((T, N, HI_OBS_DIM), np.float32), np.zeros((T, N, HI_ACT_DIM), np.float32)
        logp_b, rew_b, done_b, val_b = [np.zeros((T, N), np.float32) for _ in range(4)]
        ep_ok = ep_tot = 0

        for t in range(T):
            obs_b[t] = hi_obs
            hi_act, logp, val = manager.act(torch.from_numpy(hi_obs), min_log_std = min_ls, eps_skill = cur_eps)
            act_b[t], logp_b[t], val_b[t] = hi_act.numpy(), logp.numpy(), val.numpy()
            hi_obs, rew, dones, completed = cenv.step(hi_act.numpy(), step_draw)
            rew_b[t], done_b[t] = rew, dones.astype(np.float32)
            total_macro += N
            if completed:
                ep_tot += len(completed)
                ep_ok += sum(int(ok) for _, ok in completed)
                if exists(sampler):
                    sampler.update([i for i, _ in completed], [float(ok) for _, ok in completed])

        with torch.no_grad():
            _, _, _, next_val = manager.dists_and_value(torch.from_numpy(hi_obs), min_log_std = min_ls)
        b_obs, b_act, b_old_lp, b_old_v, b_ret, b_adv = _flatten_gae(
            obs_b, act_b, logp_b, rew_b, done_b, val_b, next_val, args.gamma, args.lam, device = device,
        )

        hi_mb, hi_epochs = min(args.minibatch, 64), max(args.epochs, 6)
        for _ in range(hi_epochs):
            perm = torch.randperm(b_obs.shape[0], device = device)
            for s0 in range(0, b_obs.shape[0], hi_mb):
                mb = perm[s0 : s0 + hi_mb]
                new_lp, s_ent, m_ent, g_ent, new_v = manager.evaluate_actions(
                    b_obs[mb], b_act[mb], min_log_std = min_ls, eps_skill = cur_eps,
                )
                act_loss = ppo_actor_loss(new_lp, b_old_lp[mb], b_adv[mb], eps_clip = args.clip_eps).mean()
                val_loss = clipped_value_loss_fn(new_v, b_old_v[mb], b_ret[mb], clip = args.clip_eps).mean()
                ent_bonus = s_ec * s_ent.mean() + m_ec * m_ent.mean() + g_ec * g_ent.mean()
                _ppo_step(optimizer, manager, act_loss + 0.5 * val_loss - ent_bonus)

        if upd == 1 or upd % args.log_every == 0 or upd == total_updates or upd in stage_upds:
            ev, hist, mir = evaluate_composer(
                manager, bank, target_topo = args.target, w_levels = EVAL_LEVELS,
                n_envs = eval_n, max_macro_steps = args.max_macro_steps,
                macro_k = args.macro_k, dr = dr, eval_env = eval_cenv,
            )
            ev_s = ' '.join(f'w{k:.2f}={v * 100:5.1f}%' for k, v in ev.items())
            h_s = ' '.join(f'{s[:4]}={hist[i] * 100:3.0f}%' for i, s in enumerate(ATOMIC_SKILLS))
            mode = 'POLISH' if in_polish else args.method.upper()
            print(
                f'[T2|{args.target:15s}|{mode:6s}] upd={upd:3d}/{total_updates} macro={total_macro:6d} '
                f'({time.perf_counter() - t0:5.1f}s) f*={f_raw:.2f} tr={ep_ok / max(ep_tot, 1) * 100:5.1f}% | '
                f'{ev_s} | [{h_s}] mir={mir * 100:2.0f}%{_curv_tag(manager)}',
                flush = True,
            )
            if exists(args.save_ckpt) and ev[1.0] >= best_native:
                best_native = ev[1.0]
                save_knot_ckpt(
                    manager, args.save_ckpt, kind = 'composer', name = args.target,
                    meta = dict(eval = ev, hist = hist.tolist(), upd = upd),
                )
            if exists(args.save_stages_dir) and upd in stage_upds:
                save_knot_ckpt(
                    manager, args.save_stages_dir / f'compose_{args.target}_upd{upd:03d}.pt',
                    kind = 'composer', name = args.target,
                    meta = dict(eval = ev, hist = hist.tolist(), upd = upd, f_raw = f_raw),
                )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description = 'End-to-End Hierarchical Knot Tying via Atomic SGS Tiers.')
    p.add_argument('--tier', type = int, choices = [1, 2], default = 1)
    p.add_argument('--skill', choices = list(ATOMIC_SKILLS) + ['skin_stitch'], default = 'wind')
    p.add_argument('--target', choices = list(TOPO_TARGETS.keys()), default = 'overhand')
    p.add_argument('--skill-dir', type = Path, default = Path('ckpts/knot'))
    p.add_argument('--method', choices = ['sgs', 'native'], default = 'sgs')
    p.add_argument('--device', type = str, default = 'auto')
    p.add_argument('--no-fused-kernel', action = 'store_true')
    p.add_argument('--arch', choices = ['hyperbolic', 'resnorm'], default = 'hyperbolic')
    p.add_argument('--depth', type = int, default = 2)
    p.add_argument('--hyp-mode', choices = ['hyperplane', 'antipodal'], default = 'hyperplane')
    p.add_argument('--hyp-hybrid', action = argparse.BooleanOptionalAction, default = None)
    p.add_argument('--curvature', type = float, default = None)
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
    p.add_argument('--no-dr', action = 'store_true')
    p.add_argument('--n-envs', type = int, default = 128)
    p.add_argument('--eval-envs', type = int, default = 120)
    p.add_argument('--hidden', type = int, default = 256)
    p.add_argument('--updates', type = int, default = 240)
    p.add_argument('--native-polish', type = int, default = 40)
    p.add_argument('--rollout-steps', type = int, default = 48)
    p.add_argument('--hi-rollout-steps', type = int, default = 16)
    p.add_argument('--max-ep-steps', type = int, default = None)
    p.add_argument('--max-macro-steps', type = int, default = 16)
    p.add_argument('--macro-k', type = int, default = 8)
    p.add_argument('--lr', type = float, default = 3e-4)
    p.add_argument('--epochs', type = int, default = 4)
    p.add_argument('--minibatch', type = int, default = 512)
    p.add_argument('--gamma', type = float, default = 0.99)
    p.add_argument('--lam', type = float, default = 0.95)
    p.add_argument('--clip-eps', type = float, default = 0.2)
    p.add_argument('--ent-coef', type = float, default = 0.0005)
    p.add_argument('--hi-ent-coef', type = float, default = 0.004)
    p.add_argument('--retain-budget', type = float, default = 0.28)
    p.add_argument('--seed', type = int, default = 42)
    p.add_argument('--log-every', type = int, default = 15)
    p.add_argument('--save-ckpt', type = Path, default = None)
    p.add_argument('--save-stages-dir', type = Path, default = None)
    p.add_argument('--load-ckpt', type = Path, default = None)
    p.add_argument('--video-out', type = Path, default = None)
    p.add_argument('--webp-out', type = Path, default = None)
    p.add_argument('--eval-only', action = 'store_true')
    return p.parse_args()


def main():
    args = parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    (train_tier1 if args.tier == 1 else train_tier2_composer)(args)


if __name__ == '__main__':
    main()
