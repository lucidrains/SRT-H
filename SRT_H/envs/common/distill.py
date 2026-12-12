"""Privileged-state teacher -> visuomotor student DAgger distillation via `x_ppo.DaggerDistiller`."""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from einops import einsum, rearrange
from torch import Tensor, nn
from torch.distributions import Bernoulli, Categorical, Normal, kl_divergence
from x_ppo import DaggerDistiller

from SRT_H.SRT_H import AcceptVideoSwin, SRT
from SRT_H.envs.common.bimanual import build_proprio_joint, build_sensor_tactile
from SRT_H.envs.common.srt_runner import DemoDataset, TokenFn, exists, images_to_video_tensor


def _l2norm(t: Tensor) -> Tensor:
    return F.normalize(t, dim = -1)


def _extract_pixel_proprio_tactile(env) -> tuple[np.ndarray, np.ndarray]:
    """Read deployable robot proprioception + physical jaw sensors matching `obs_mode = 'pixels'`."""
    d0, d1 = env.sim.instrument_state(0), env.sim.instrument_state(1)
    tool_oh = None
    if hasattr(env, '_right_tool'):
        n_tools = int(env.joint_dim - 20) if env.obs_mode == 'pixels' else (3 if env.joint_dim == 68 else 4)
        tool_oh = np.zeros(n_tools, dtype = np.float64)
        tool_oh[min(n_tools - 1, max(0, int(env._right_tool)))] = 1.0
    jaws = env._inst_jaw if hasattr(env, '_inst_jaw') else env._driver_jaw
    joint = build_proprio_joint(d0, d1, jaws[0], jaws[1], tool_oh)
    tactile = build_sensor_tactile(d0, d1, env.sim.jaw_state(0), env.sim.jaw_state(1))
    return joint, tactile


class AsymmetricSRTEnv:
    """Single-env (`num_envs = 1`) auto-resetting wrapper exposing deployable student obs + privileged teacher obs."""

    num_envs = 1

    def __init__(
        self,
        env,
        *,
        train_seeds: list[int],
        phase_to_right_tool: dict[int, int] | None = None,
        proprio_fn: Callable = _extract_pixel_proprio_tactile,
    ):
        assert env.obs_mode == 'state_pixels', f'AsymmetricSRTEnv requires `obs_mode="state_pixels"`, got `{env.obs_mode}`'
        self.env = env
        self.train_seeds = list(train_seeds)
        self.phase_to_right_tool = phase_to_right_tool
        self.proprio_fn = proprio_fn
        self._seed_cursor = 0
        self.completed_episodes = 0
        self.successful_episodes = 0

    def _pack_obs(self, raw_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        s_joint, s_tac = self.proprio_fn(self.env)
        return {
            'joint_state': s_joint[None],
            'tactile': s_tac[None],
            'images': raw_obs['images'][None],
            'teacher_joint': raw_obs['joint_state'][None],
            'teacher_tactile': raw_obs['tactile'][None],
        }

    def reset(self):
        seed = self.train_seeds[self._seed_cursor % len(self.train_seeds)]
        self._seed_cursor += 1
        raw_obs, info = self.env.reset(seed = seed)
        return self._pack_obs(raw_obs), info

    def step(self, actions: dict[str, Tensor]):
        act = actions['actions'][0, 0].detach().cpu().numpy().astype(np.float32)
        phase = int(actions['phase'][0].item())
        step_kw = {}
        if exists(self.phase_to_right_tool) and phase in self.phase_to_right_tool:
            step_kw['right_tool'] = self.phase_to_right_tool[phase]

        raw_obs, rew, term, trunc, info = self.env.step(act, **step_kw)
        done = bool(term or trunc)
        if done:
            self.completed_episodes += 1
            if info.get('is_success', False):
                self.successful_episodes += 1
            next_obs, _ = self.reset()
        else:
            next_obs = self._pack_obs(raw_obs)

        return (
            next_obs,
            np.array([rew], dtype = np.float32),
            np.array([term], dtype = bool),
            np.array([trunc], dtype = bool),
            info,
        )


class _SRTTeacherModule(nn.Module):
    """Frozen privileged-state `SRT` emitting `(actions, phase, is_corr)` distributions for `DaggerDistiller`."""

    def __init__(self, model: SRT, token_fn: TokenFn, dim: int, temperature: float = 0.1):
        super().__init__()
        self.model = model
        self.token_fn = token_fn
        self.dim = dim
        self.temperature = temperature

    def forward(self, state: dict[str, Tensor]) -> dict[str, torch.distributions.Distribution]:
        joint, tactile = state['joint'], state['tactile']
        tok = self.token_fn(joint, tactile, self.dim)
        pred_task, is_corr_embed, _ = self.model.high_level_policy(
            state_tokens = tok, joint_state = joint, tactile_input = tactile.unsqueeze(1),
        )
        t_bank = self.model.task_indexer.command_embeds.to(pred_task.device)
        phase_logits = einsum(_l2norm(pred_task), _l2norm(t_bank), 'b d, n d -> b n') / self.temperature
        is_corr_prob = self.model.high_level_policy.to_corrective_pred(is_corr_embed).clamp(1e-5, 1.0 - 1e-5)

        lang = t_bank[phase_logits.argmax(dim = -1)]
        pred_chunk = self.model.low_level_policy(
            state_tokens = tok, joint_state = joint, tactile_input = tactile.unsqueeze(1), lang_condition = lang,
        )
        return dict(
            actions = Normal(pred_chunk, torch.ones_like(pred_chunk)),
            phase = Categorical(logits = phase_logits),
            is_corr = Bernoulli(probs = is_corr_prob),
        )


class _SRTStudentModule(nn.Module):
    """Visuomotor `SRT` student consuming cached frozen backbone features for fast `DaggerDistiller` training."""

    def __init__(
        self,
        model: SRT,
        *,
        temperature: float = 0.1,
        obs_noise_std: float = 0.005,
        feat_noise_std: float = 0.005,
    ):
        super().__init__()
        self.model = model
        self.temperature = temperature
        self.obs_noise_std = obs_noise_std
        self.feat_noise_std = feat_noise_std

    def forward(self, state: dict[str, Tensor]) -> dict[str, torch.distributions.Distribution]:
        joint, tactile = state['joint'], state['tactile']
        ll_f = state['ll_feats'].view(torch.float16).float()
        hl_f = state['hl_feats'].view(torch.float16).float()

        if self.training:
            if self.obs_noise_std > 0.0:
                joint = joint + torch.randn_like(joint) * self.obs_noise_std
                tactile = tactile + torch.randn_like(tactile) * self.obs_noise_std
            if self.feat_noise_std > 0.0:
                ll_f = ll_f + torch.randn_like(ll_f) * self.feat_noise_std
                hl_f = hl_f + torch.randn_like(hl_f) * self.feat_noise_std

        hl_wrap = self.model.high_level_policy.accept_video_wrapper.model
        if hl_wrap.add_time_pos_emb:
            hl_f = hl_f + rearrange(hl_wrap.pos_emb[:hl_f.shape[1]], 't d -> 1 t 1 d')
        hl_tokens = rearrange(hl_f, 'b t n d -> b (t n) d')

        pred_task, is_corr_embed, _ = self.model.high_level_policy(
            state_tokens = hl_tokens, joint_state = joint, tactile_input = tactile.unsqueeze(1),
        )
        t_bank = self.model.task_indexer.command_embeds.to(pred_task.device)
        phase_logits = einsum(_l2norm(pred_task), _l2norm(t_bank), 'b d, n d -> b n') / self.temperature
        is_corr_prob = self.model.high_level_policy.to_corrective_pred(is_corr_embed).clamp(1e-5, 1.0 - 1e-5)

        hard_lang = t_bank[phase_logits.argmax(dim = -1)]
        if self.training:
            soft_lang = phase_logits.softmax(dim = -1) @ t_bank
            lang = soft_lang + (hard_lang - soft_lang).detach()
        else:
            lang = hard_lang

        ll_wrap = self.model.low_level_policy.accept_video_wrapper
        if ll_wrap.add_time_pos_emb:
            ll_f = ll_f + rearrange(ll_wrap.pos_emb[:ll_f.shape[1]], 't d -> 1 t 1 d')
        ll_tokens = rearrange(self.model.low_level_policy.to_state_tokens(ll_f), 'b t n d -> b (t n) d')

        pred_chunk = self.model.low_level_policy(
            state_tokens = ll_tokens, joint_state = joint, tactile_input = tactile.unsqueeze(1), lang_condition = lang,
        )
        return dict(
            actions = Normal(pred_chunk, torch.ones_like(pred_chunk)),
            phase = Categorical(logits = phase_logits),
            is_corr = Bernoulli(probs = is_corr_prob),
        )


def collect_pixel_norm_stats(env, demos: list, *, ref_action_stats: Tensor, proprio_fn: Callable = _extract_pixel_proprio_tactile) -> DemoDataset:
    """Compute exact deployable `obs_mode = 'pixels'` proprio/tactile normalization stats from teacher rollouts."""
    assert env.obs_mode == 'state', 'pass the fast `obs_mode="state"` env to compute pixel proprio stats without rendering'
    all_s, all_t = [], []
    for seed, d in enumerate(demos):
        env.reset(seed = seed)
        for i in range(len(d.actions)):
            sj, st = proprio_fn(env)
            all_s.append(sj)
            all_t.append(st)
            step_kw = dict(right_tool = int(d.right_tools[i])) if hasattr(d, 'right_tools') else {}
            env.step(d.actions[i], **step_kw)

    s_arr, t_arr = np.asarray(all_s, dtype = np.float32), np.asarray(all_t, dtype = np.float32)
    return DemoDataset(
        states = torch.zeros((0, s_arr.shape[1]), dtype = torch.float32),
        tactiles = torch.zeros((0, t_arr.shape[1]), dtype = torch.float32),
        action_chunks = torch.zeros((0, 1, 20), dtype = torch.float32),
        phase_ids = torch.zeros((0,), dtype = torch.long),
        jaw_flip_indices = np.zeros((0,), dtype = np.int64),
        obs_mean = torch.tensor(s_arr.mean(axis = 0), dtype = torch.float32),
        obs_std = torch.tensor(np.maximum(s_arr.std(axis = 0), 1e-2), dtype = torch.float32),
        tac_mean = torch.tensor(t_arr.mean(axis = 0), dtype = torch.float32),
        tac_std = torch.tensor(np.maximum(t_arr.std(axis = 0), 1e-2), dtype = torch.float32),
        action_norm_stats = ref_action_stats.clone(),
    )


def train_state_teacher_dagger(
    teacher: SRT,
    env,
    *,
    dataset: DemoDataset,
    expert_fn: Callable,
    token_fn: TokenFn,
    train_seeds: list[int],
    phase_to_right_tool: dict[int, int] | None = None,
    dim: int = 96,
    pretrain_steps: int = 1600,
    pretrain_epochs: int = 12,
    cycles: int = 5,
    collect_steps: int = 500,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    jaw_loss_weight: float = 2.5,
    device: torch.device = torch.device('cpu'),
) -> dict[str, list[float]]:
    """Train a privileged-state `SRT` teacher from a Markovian expert via `x_ppo.DaggerDistiller`."""
    teacher.to(device)
    obs_m, obs_s = dataset.obs_mean.to(device), dataset.obs_std.to(device)
    tac_m, tac_s = dataset.tac_mean.to(device), dataset.tac_std.to(device)
    act_s = dataset.action_norm_stats[1].to(device).clamp(min = 1e-2)
    dim_w = torch.ones(20, device = device)
    dim_w[[9, 19]] = jaw_loss_weight
    dim_w = dim_w / dim_w.mean()

    class _StateWrap:
        num_envs = 1

        def __init__(self):
            self.seeds, self.cur, self.ep, self.succ = list(train_seeds), 0, 0, 0

        def reset(self):
            s = self.seeds[self.cur % len(self.seeds)]
            self.cur += 1
            obs, info = env.reset(seed = s)
            return {'joint_state': obs['joint_state'][None], 'tactile': obs['tactile'][None]}, info

        def step(self, actions):
            act = actions['actions'][0, 0].detach().cpu().numpy().astype(np.float32)
            p = int(actions['phase'][0].item())
            step_kw = dict(right_tool = phase_to_right_tool[p]) if (exists(phase_to_right_tool) and p in phase_to_right_tool) else {}
            obs, rew, term, trunc, info = env.step(act, **step_kw)
            if term or trunc:
                self.ep += 1
                self.succ += int(info.get('is_success', False))
                nxt, _ = self.reset()
            else:
                nxt = {'joint_state': obs['joint_state'][None], 'tactile': obs['tactile'][None]}
            return nxt, np.array([rew], np.float32), np.array([term], bool), np.array([trunc], bool), info

    wrap = _StateWrap()
    mod = _SRTTeacherModule(teacher, token_fn, dim)

    def s_state_fn(obs, info, step):
        return dict(joint = (obs['joint_state'].float() - obs_m) / obs_s, tactile = (obs['tactile'].float() - tac_m) / tac_s)

    def exp_act_fn(t_in, info, step):
        act, p = expert_fn(env)
        return dict(
            actions = torch.tensor(act[None, None], dtype = torch.float32, device = device),
            phase = torch.tensor([p], dtype = torch.long, device = device),
            is_corr = torch.zeros(1, dtype = torch.float32, device = device),
        )

    def loss_fn(s_out, t_out, label, info):
        act_l1 = (((s_out['actions'].mean - label['actions']).abs() / act_s) * dim_w).mean(dim = (-2, -1))
        ph_ce = F.cross_entropy(s_out['phase'].logits, label['phase'].long().reshape(-1), reduction = 'none')
        cr_bce = F.binary_cross_entropy(s_out['is_corr'].probs.clamp(1e-5, 1.0 - 1e-5), label['is_corr'].float(), reduction = 'none')
        return act_l1 + 0.5 * ph_ce + 0.25 * cr_bce

    opt = torch.optim.AdamW(teacher.parameters(), lr = lr, weight_decay = 1e-4)
    est = max(1, (pretrain_steps // batch_size + 1) * pretrain_epochs + sum(
        ((pretrain_steps + (c + 1) * collect_steps) // batch_size + 1) * epochs for c in range(cycles)
    ))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max = est, eta_min = lr * 0.04)
    dist = DaggerDistiller(
        mod, env = wrap, teacher_action_fn = exp_act_fn, optimizer = opt,
        student_state_fn = s_state_fn, loss_fn = loss_fn, on_train_step = sched.step,
        buffer_size = max(8_000, pretrain_steps + cycles * collect_steps), batch_size = batch_size,
        epochs = epochs, max_grad_norm = 1.0, device = device,
    )

    losses = []
    st = dist.pretrain(pretrain_steps, epochs = pretrain_epochs)
    losses.append(float(st['loss']))
    print(f'      [teacher pretrain] buf={st["buffer"]:4d} loss={st["loss"]:.4f} ep_succ={wrap.succ}/{wrap.ep}', flush = True)
    for c in range(cycles):
        beta = max(0.0, 0.65 * (1.0 - c / max(cycles - 1, 1))) if cycles > 1 else 0.0
        st = dist.step(collect_steps, epochs = epochs, sample = False, beta = beta, episode_level_beta = False, student_noise = 0.02)
        losses.append(float(st['loss']))
        print(f'      [teacher cycle {c + 1}/{cycles}] buf={st["buffer"]:4d} beta={beta:.2f} loss={st["loss"]:.4f} ep_succ={wrap.succ}/{wrap.ep}', flush = True)
    teacher.eval()
    return {'loss': losses}


def distill_visuomotor_srt(
    student: SRT,
    teacher: SRT,
    asym_env: AsymmetricSRTEnv,
    *,
    student_stats: DemoDataset,
    teacher_stats: DemoDataset,
    teacher_token_fn: TokenFn,
    teacher_dim: int = 96,
    privileged_slice: slice = slice(24, None),
    pretrain_steps: int = 1050,
    pretrain_epochs: int = 8,
    cycles: int = 5,
    collect_steps: int = 450,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 1e-3,
    buffer_size: int = 3_600,
    rep_align_weight: float = 0.5,
    aux_loss_weight: float = 0.5,
    phase_loss_weight: float = 0.5,
    jaw_loss_weight: float = 2.5,
    student_noise: float = 0.015,
    device: torch.device = torch.device('cpu'),
) -> dict[str, list[float]]:
    """Distill a privileged-state `SRT` teacher into a visuomotor `SRT` student using `x_ppo.DaggerDistiller`."""
    assert isinstance(student.high_level_policy.accept_video_wrapper, AcceptVideoSwin), 'requires pretrained AcceptVideoSwin on student HLP'

    teacher.to(device).eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    student.to(device)
    ll_backbone = student.low_level_policy.image_model.eval()
    hl_backbone = student.high_level_policy.accept_video_wrapper.model.image_net.eval()
    for net in (ll_backbone, hl_backbone):
        for p in net.parameters():
            p.requires_grad_(False)

    s_obs_mean, s_obs_std = student_stats.obs_mean.to(device), student_stats.obs_std.to(device)
    s_tac_mean, s_tac_std = student_stats.tac_mean.to(device), student_stats.tac_std.to(device)
    t_obs_mean, t_obs_std = teacher_stats.obs_mean.to(device), teacher_stats.obs_std.to(device)
    t_tac_mean, t_tac_std = teacher_stats.tac_mean.to(device), teacher_stats.tac_std.to(device)
    action_std = student_stats.action_norm_stats[1].to(device).clamp(min = 1e-2)

    dim_weights = torch.ones(20, device = device)
    dim_weights[[9, 19]] = jaw_loss_weight
    dim_weights = dim_weights / dim_weights.mean()

    aux_dim = int(teacher_stats.obs_mean[privileged_slice].numel())
    enc_dim = student.low_level_policy.dim
    aux_head = nn.Sequential(
        nn.LayerNorm(enc_dim * 2),
        nn.Linear(enc_dim * 2, enc_dim),
        nn.SiLU(),
        nn.Linear(enc_dim, aux_dim),
    ).to(device)

    @torch.no_grad()
    def student_state_fn(obs: dict[str, Tensor], info: dict, step: int) -> dict[str, Tensor]:
        ll_backbone.eval()
        hl_backbone.eval()
        vid = images_to_video_tensor(obs['images'], device = device)
        t = vid.shape[2]
        flat_imgs = rearrange(vid, 'b c t h w -> (b t) c h w')
        ll_f = rearrange(ll_backbone(flat_imgs), '(b t) ... -> b t ...', t = t).half().view(torch.int16)
        hl_f = rearrange(hl_backbone(flat_imgs), '(b t) ... -> b t ...', t = t).half().view(torch.int16)
        return dict(
            joint = (obs['joint_state'].float() - s_obs_mean) / s_obs_std,
            tactile = (obs['tactile'].float() - s_tac_mean) / s_tac_std,
            ll_feats = ll_f,
            hl_feats = hl_f,
        )

    def teacher_obs_fn(obs: dict[str, Tensor], info: dict, step: int) -> dict[str, Tensor]:
        return dict(
            joint = (obs['teacher_joint'].float() - t_obs_mean) / t_obs_std,
            tactile = (obs['teacher_tactile'].float() - t_tac_mean) / t_tac_std,
        )

    def aux_obs_fn(obs: dict[str, Tensor], info: dict, step: int) -> Tensor:
        return (obs['teacher_joint'].float()[:, privileged_slice] - t_obs_mean[privileged_slice]) / t_obs_std[privileged_slice]

    step_hist: dict[str, list[float]] = {'total': [], 'low_level': [], 'high_level': [], 'aux': []}

    def aux_loss_fn(enc_tokens: Tensor, aux_target: Tensor) -> Tensor:
        pooled = torch.cat([enc_tokens[:, 1:-1].mean(dim = 1), enc_tokens[:, -1]], dim = -1)
        loss = F.smooth_l1_loss(aux_head(pooled), aux_target, reduction = 'none').mean(dim = -1)
        step_hist['aux'].append(float(loss.mean().detach().item()))
        return loss

    def srt_distill_loss_fn(student_out, teacher_out, label, info) -> Tensor:
        pred_a = student_out['actions'].mean
        targ_a = teacher_out['actions'].mean.detach() if exists(teacher_out) else label['actions'].detach()
        act_l1 = (((pred_a - targ_a).abs() / action_std) * dim_weights).mean(dim = (-2, -1))

        s_phase = student_out['phase']
        t_idx = label['phase'].long().reshape(s_phase.batch_shape)
        phase_ce = F.cross_entropy(s_phase.logits, t_idx, reduction = 'none')
        phase_loss = 0.5 * phase_ce + 0.5 * kl_divergence(teacher_out['phase'], s_phase) if exists(teacher_out) else phase_ce

        s_corr = student_out['is_corr'].probs.clamp(1e-5, 1.0 - 1e-5)
        t_corr = teacher_out['is_corr'].probs.detach() if exists(teacher_out) else label['is_corr'].float().detach()
        corr_loss = F.binary_cross_entropy(s_corr, t_corr, reduction = 'none')

        tot = act_l1 + phase_loss_weight * phase_loss + 0.25 * corr_loss
        step_hist['low_level'].append(float(act_l1.mean().detach().item()))
        step_hist['high_level'].append(float(phase_loss.mean().detach().item()))
        step_hist['total'].append(float(tot.mean().detach().item()))
        return tot

    student_mod = _SRTStudentModule(student)
    teacher_mod = _SRTTeacherModule(teacher, teacher_token_fn, teacher_dim)

    train_params = [p for p in student.parameters() if p.requires_grad] + list(aux_head.parameters())
    optimizer = torch.optim.AdamW(train_params, lr = lr, weight_decay = 1e-4)

    est_batches = max(1, (pretrain_steps // batch_size + 1) * pretrain_epochs + sum(
        (min(buffer_size, pretrain_steps + (c + 1) * collect_steps) // batch_size + 1) * epochs for c in range(cycles)
    ))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = est_batches, eta_min = lr * 0.05)

    distiller = DaggerDistiller(
        student_mod,
        teacher_mod,
        env = asym_env,
        optimizer = optimizer,
        student_state_fn = student_state_fn,
        teacher_obs_fn = teacher_obs_fn,
        loss_fn = srt_distill_loss_fn,
        recompute_teacher_out = True,
        student_layer = student.low_level_policy.decoder,
        teacher_layer = teacher.low_level_policy.decoder,
        rep_align_weight = rep_align_weight,
        aux_obs_fn = aux_obs_fn,
        aux_loss_fn = aux_loss_fn,
        aux_layer = student.low_level_policy.encoder,
        aux_loss_weight = aux_loss_weight,
        buffer_size = buffer_size,
        buffer_device = 'cpu',
        batch_size = batch_size,
        epochs = epochs,
        max_grad_norm = 1.0,
        on_train_step = scheduler.step,
        device = device,
    )

    history: dict[str, list[float]] = {'total': [], 'low_level': [], 'high_level': [], 'alignment': [], 'aux': [], 'beta': []}

    def _record(tag: str, stats: dict):
        bd = stats['loss_breakdown']
        pol = float(bd.policy) if exists(bd) else float(stats['loss'])
        ali = float(bd.alignment) if (exists(bd) and exists(bd.alignment)) else 0.0
        aux = float(bd.aux) if (exists(bd) and exists(bd.aux)) else 0.0
        tot = float(stats['loss'])
        beta = float(stats.get('beta', 1.0))
        history['total'].append(tot)
        history['low_level'].append(pol)
        history['high_level'].append(ali)
        history['alignment'].append(ali)
        history['aux'].append(aux)
        history['beta'].append(beta)
        print(
            f'      [{tag}] buf={stats["buffer"]:4d} beta={beta:.2f} | '
            f'total={tot:.4f} policy={pol:.4f} align={ali:.4f} aux={aux:.4f} | '
            f'ep_succ={asym_env.successful_episodes}/{asym_env.completed_episodes}',
            flush = True,
        )

    pre = distiller.pretrain(pretrain_steps, epochs = pretrain_epochs, return_loss_breakdown = True)
    _record('pretrain', pre)

    for cycle in range(cycles):
        beta = max(0.0, 0.75 * (1.0 - cycle / max(cycles - 1, 1))) if cycles > 1 else 0.0
        stats = distiller.step(
            collect_steps,
            epochs = epochs,
            sample = False,
            beta = beta,
            episode_level_beta = False,
            student_noise = student_noise,
            return_loss_breakdown = True,
        )
        _record(f'cycle {cycle + 1}/{cycles}', stats)

    # Remove forward hooks so eval rollouts carry zero hook overhead
    for cap in (distiller.student_capture, distiller.teacher_capture, distiller.aux_capture):
        if exists(cap):
            cap.handle.remove()

    student.eval()
    return {
        'total': step_hist['total'],
        'low_level': step_hist['low_level'],
        'high_level': step_hist['high_level'],
        'aux': step_hist['aux'],
        'cycles': history,
    }
