from __future__ import annotations

import copy
import os
from typing import Callable

import numpy as np
import torch
import torch.nn.functional as F
from einops import einsum, rearrange, reduce
from torch import Tensor, cat, nn, ones, ones_like, randn_like
from torch.distributions import Bernoulli, Categorical, Normal, kl_divergence
from torch.nn import Identity, LayerNorm, Linear, Module, Sequential, SiLU
from x_ppo import DaggerDistiller
from x_transformers import AttentionPool

from SRT_H.SRT_H import AcceptVideoSwin, SRT, default, exists, l2norm
from SRT_H.envs.common.bimanual import build_proprio_joint, build_sensor_tactile
from SRT_H.envs.common.srt_runner import (
    DemoDataset,
    add_video_time_pos_emb,
    build_demo_dataset,
    build_srt_policy,
    evaluate_hlp_accuracy,
    images_to_video_tensor,
)

# helpers

def _freeze(module: Module) -> Module:
    module.eval()
    for p in module.parameters():
        p.requires_grad_(False)
    return module

def _extract_pixel_proprio_tactile(env) -> tuple[np.ndarray, np.ndarray]:
    if hasattr(env.sim, 'instrument_state'):
        d0, d1 = env.sim.instrument_state(0), env.sim.instrument_state(1)
    else:
        d0, d1 = env.sim.driver_state(0), env.sim.driver_state(1)
    n_tools = int(getattr(env, 'num_right_tools', 0))
    tool_oh = None
    if hasattr(env, '_right_tool') and n_tools > 0:
        tool_oh = np.zeros(n_tools, dtype = np.float64)
        tool_oh[min(n_tools - 1, max(0, int(env._right_tool)))] = 1.0
    jaws = env._inst_jaw if hasattr(env, '_inst_jaw') else env._driver_jaw
    arm_cfg = getattr(env, 'arm_config', None)
    use_meas = bool(getattr(arm_cfg, 'uses_measured_proprio', False))
    cam_frame = env.camera_frame() if getattr(env, 'action_frame', 'world') == 'camera' and hasattr(env, 'camera_frame') else None
    joint = build_proprio_joint(d0, d1, jaws[0], jaws[1], tool_oh, use_measured = use_meas, camera_frame = cam_frame)
    tactile = build_sensor_tactile(
        d0, d1, env.sim.jaw_state(0), env.sim.jaw_state(1),
        sensor_model = getattr(env, '_tactile_sensor', None),
    )
    return joint, tactile

def _action_dim_weights(
    dim_action: int,
    jaw_action_indices: tuple[int, ...],
    jaw_loss_weight: float,
    device: torch.device,
) -> Tensor:
    weights = ones(dim_action, device = device)
    if jaw_action_indices:
        weights[list(jaw_action_indices)] = jaw_loss_weight
    return weights / weights.mean()

def _resolve_on_policy_cycles(cycles: int, on_policy_cycles: int | None) -> int:
    if exists(on_policy_cycles):
        return max(1, min(int(on_policy_cycles), max(cycles - 1, 1)))
    if cycles >= 8:
        return 3
    if cycles >= 6:
        return 2
    return 1

# env wrappers

class _SingleEnvSRTWrapper:
    num_envs = 1

    def __init__(
        self,
        env,
        *,
        train_seeds: list[int],
        phase_to_right_tool: dict[int, int] | None = None,
    ):
        self.env = env
        self.train_seeds = list(train_seeds)
        self.phase_to_right_tool = phase_to_right_tool
        self._seed_cursor = 0
        self.completed_episodes = 0
        self.successful_episodes = 0

    def _pack_obs(self, raw_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        return {
            'joint_state': raw_obs['joint_state'][None],
            'tactile': raw_obs['tactile'][None],
        }

    def reset(self):
        seed = self.train_seeds[self._seed_cursor % len(self.train_seeds)]
        self._seed_cursor += 1
        raw_obs, info = self.env.reset(seed = seed)
        return self._pack_obs(raw_obs), info

    def step(self, actions: dict[str, Tensor]):
        act = actions['actions'][0, 0].detach().cpu().numpy().astype(np.float32)
        phase = int(actions['phase'][0].item())
        step_kw = (
            dict(right_tool = self.phase_to_right_tool[phase])
            if exists(self.phase_to_right_tool) and phase in self.phase_to_right_tool
            else dict()
        )

        raw_obs, rew, term, trunc, info = self.env.step(act, **step_kw)
        if term or trunc:
            self.completed_episodes += 1
            self.successful_episodes += int(info.get('is_success', False))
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

class AsymmetricSRTEnv(_SingleEnvSRTWrapper):
    def __init__(
        self,
        env,
        *,
        train_seeds: list[int],
        phase_to_right_tool: dict[int, int] | None = None,
        proprio_fn: Callable = _extract_pixel_proprio_tactile,
    ):
        assert env.obs_mode == 'state_pixels', f'AsymmetricSRTEnv requires `obs_mode="state_pixels"`, got `{env.obs_mode}`'
        super().__init__(env, train_seeds = train_seeds, phase_to_right_tool = phase_to_right_tool)
        self.proprio_fn = proprio_fn

    def _pack_obs(self, raw_obs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        s_joint, s_tac = self.proprio_fn(self.env)
        return {
            'joint_state': s_joint[None],
            'tactile': s_tac[None],
            'images': raw_obs['images'][None],
            'teacher_joint': raw_obs['joint_state'][None],
            'teacher_tactile': raw_obs['tactile'][None],
        }

# modules

class AuxiliaryStateHead(Module):
    def __init__(
        self,
        dim_context: int,
        dim_out: int,
        *,
        dim: int | None = None,
        dim_hidden: int | None = None,
        num_pooled_tokens: int = 1,
        heads: int = 4,
        dim_head: int = 32,
    ):
        super().__init__()
        dim = default(dim, dim_context)
        dim_hidden = default(dim_hidden, dim)

        self.mean_proj = Linear(dim_context, dim) if dim_context != dim else Identity()
        self.pool = AttentionPool(
            dim,
            num_pooled_tokens = num_pooled_tokens,
            dim_context = dim_context,
            heads = heads,
            dim_head = dim_head,
        )
        dim_cat = dim * (1 + num_pooled_tokens)
        self.net = Sequential(
            LayerNorm(dim_cat),
            Linear(dim_cat, dim_hidden),
            SiLU(),
            Linear(dim_hidden, dim_out),
        )

    def forward(self, tokens: Tensor) -> Tensor:
        mean_tok = self.mean_proj(reduce(tokens, 'b n d -> b d', 'mean'))
        attn_tok = rearrange(self.pool(tokens), 'b n d -> b (n d)')
        return self.net(cat((mean_tok, attn_tok), dim = -1))

class _SRTTeacherModule(Module):
    def __init__(
        self,
        model: SRT,
        *,
        temperature: float = 0.1,
        obs_noise_std: float = 0.0,
        prob_eps: float = 1e-5,
    ):
        super().__init__()
        assert exists(model.state_tokenizer), 'state teacher requires `model.state_tokenizer`'
        self.model = model
        self.temperature = temperature
        self.obs_noise_std = obs_noise_std
        self.prob_eps = prob_eps

    def forward(self, state: dict[str, Tensor]) -> dict[str, torch.distributions.Distribution]:
        joint, tactile = state['joint'], state['tactile']
        if self.training and self.obs_noise_std > 0.0:
            joint = joint + randn_like(joint) * self.obs_noise_std
            tactile = tactile + randn_like(tactile) * self.obs_noise_std

        tactile_seq = rearrange(tactile, 'b d -> b 1 d')
        tokens = self.model.state_tokenizer(joint, tactile_seq)
        pred_task, is_corr_embed, _ = self.model.high_level_policy(
            state_tokens = tokens,
            joint_state = joint,
            tactile_input = tactile_seq,
        )
        t_bank = self.model.task_indexer.command_embeds.to(pred_task.device)
        phase_logits = einsum(l2norm(pred_task), l2norm(t_bank), 'b d, n d -> b n') / self.temperature
        is_corr_prob = self.model.high_level_policy.to_corrective_pred(is_corr_embed).clamp(self.prob_eps, 1.0 - self.prob_eps)

        lang = t_bank[phase_logits.argmax(dim = -1)]
        pred_chunk = self.model.low_level_policy(
            state_tokens = tokens,
            joint_state = joint,
            tactile_input = tactile_seq,
            lang_condition = lang,
        )
        return dict(
            actions = Normal(pred_chunk, ones_like(pred_chunk)),
            phase = Categorical(logits = phase_logits),
            is_corr = Bernoulli(probs = is_corr_prob),
        )

class _SRTStudentModule(Module):
    def __init__(
        self,
        model: SRT,
        *,
        temperature: float = 0.1,
        obs_noise_std: float = 0.005,
        feat_noise_std: float = 0.005,
        prob_eps: float = 1e-5,
        hlp_proprio_dim: int = 20,
        hlp_tool_noise_std: float = 2.0,
    ):
        super().__init__()
        self.model = model
        self.temperature = temperature
        self.obs_noise_std = obs_noise_std
        self.feat_noise_std = feat_noise_std
        self.prob_eps = prob_eps
        self.hlp_proprio_dim = hlp_proprio_dim
        self.hlp_tool_noise_std = hlp_tool_noise_std

    def forward(self, state: dict[str, Tensor]) -> dict[str, torch.distributions.Distribution]:
        joint, tactile = state['joint'], state['tactile']
        ll_f = state['ll_feats'].view(torch.float16).float()
        hl_f = state['hl_feats'].view(torch.float16).float()

        if self.training:
            if self.obs_noise_std > 0.0:
                joint = joint + randn_like(joint) * self.obs_noise_std
                tactile = tactile + randn_like(tactile) * self.obs_noise_std
            if self.feat_noise_std > 0.0:
                ll_f = ll_f + randn_like(ll_f) * self.feat_noise_std
                hl_f = hl_f + randn_like(hl_f) * self.feat_noise_std

        hl_f = add_video_time_pos_emb(hl_f, self.model.high_level_policy.accept_video_wrapper.model)
        hl_tokens = rearrange(hl_f, 'b t n d -> b (t n) d')

        # corrupt previous-step tool one-hot for HLP during training so phase prediction relies on vision
        hl_joint = joint
        if self.training and self.hlp_tool_noise_std > 0.0 and joint.shape[-1] > self.hlp_proprio_dim:
            hl_joint = joint.clone()
            hl_joint[:, self.hlp_proprio_dim:] = randn_like(hl_joint[:, self.hlp_proprio_dim:]) * self.hlp_tool_noise_std

        tactile_seq = rearrange(tactile, 'b d -> b 1 d')
        pred_task, is_corr_embed, _ = self.model.high_level_policy(
            state_tokens = hl_tokens,
            joint_state = hl_joint,
            tactile_input = tactile_seq,
        )
        t_bank = self.model.task_indexer.command_embeds.to(pred_task.device)
        phase_logits = einsum(l2norm(pred_task), l2norm(t_bank), 'b d, n d -> b n') / self.temperature
        is_corr_prob = self.model.high_level_policy.to_corrective_pred(is_corr_embed).clamp(self.prob_eps, 1.0 - self.prob_eps)

        hard_lang = t_bank[phase_logits.argmax(dim = -1)]
        if self.training:
            soft_lang = phase_logits.softmax(dim = -1) @ t_bank
            lang = soft_lang + (hard_lang - soft_lang).detach()
        else:
            lang = hard_lang

        ll_f = add_video_time_pos_emb(ll_f, self.model.low_level_policy.accept_video_wrapper)
        ll_tokens = rearrange(self.model.low_level_policy.to_state_tokens(ll_f), 'b t n d -> b (t n) d')

        pred_chunk = self.model.low_level_policy(
            state_tokens = ll_tokens,
            joint_state = joint,
            tactile_input = tactile_seq,
            lang_condition = lang,
        )
        return dict(
            actions = Normal(pred_chunk, ones_like(pred_chunk)),
            phase = Categorical(logits = phase_logits),
            is_corr = Bernoulli(probs = is_corr_prob),
        )

# stats & training

def collect_pixel_norm_stats(
    env,
    demos: list,
    *,
    ref_action_stats: Tensor,
    proprio_fn: Callable = _extract_pixel_proprio_tactile,
    norm_eps: float = 1e-2,
) -> DemoDataset:
    assert env.obs_mode == 'state', 'pass the fast `obs_mode="state"` env to compute pixel proprio stats without rendering'
    all_s, all_t = [], []
    for seed, d in enumerate(demos):
        env.reset(seed = seed)
        for i in range(len(d.actions)):
            sj, st = proprio_fn(env)
            all_s.append(sj)
            all_t.append(st)
            step_kw = dict(right_tool = int(d.right_tools[i])) if hasattr(d, 'right_tools') else dict()
            env.step(d.actions[i], **step_kw)

    s_arr, t_arr = np.asarray(all_s, dtype = np.float32), np.asarray(all_t, dtype = np.float32)
    dim_action = int(ref_action_stats.shape[-1])
    return DemoDataset(
        states = torch.zeros((0, s_arr.shape[1]), dtype = torch.float32),
        tactiles = torch.zeros((0, t_arr.shape[1]), dtype = torch.float32),
        action_chunks = torch.zeros((0, 1, dim_action), dtype = torch.float32),
        phase_ids = torch.zeros((0,), dtype = torch.long),
        jaw_flip_indices = np.zeros((0,), dtype = np.int64),
        obs_mean = torch.tensor(s_arr.mean(axis = 0), dtype = torch.float32),
        obs_std = torch.tensor(np.maximum(s_arr.std(axis = 0), norm_eps), dtype = torch.float32),
        tac_mean = torch.tensor(t_arr.mean(axis = 0), dtype = torch.float32),
        tac_std = torch.tensor(np.maximum(t_arr.std(axis = 0), norm_eps), dtype = torch.float32),
        action_norm_stats = ref_action_stats.clone(),
    )

def train_state_teacher_dagger(
    teacher: SRT,
    env,
    *,
    dataset: DemoDataset,
    expert_fn: Callable,
    train_seeds: list[int],
    phase_to_right_tool: dict[int, int] | None = None,
    pretrain_steps: int = 1600,
    pretrain_epochs: int = 12,
    cycles: int = 5,
    collect_steps: int = 500,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 1.2e-3,
    weight_decay: float = 1e-4,
    min_lr_scale: float = 0.04,
    max_grad_norm: float = 1.0,
    temperature: float = 0.1,
    prob_eps: float = 1e-5,
    norm_eps: float = 1e-2,
    jaw_action_indices: tuple[int, ...] = (9, 19),
    jaw_loss_weight: float = 2.5,
    phase_loss_weight: float = 0.5,
    corrective_loss_weight: float = 0.25,
    beta_start: float = 0.65,
    obs_noise_std: float = 0.0,
    student_noise: float = 0.02,
    min_buffer_size: int = 8_000,
    eval_fn: Callable[[], float] | None = None,
    device: torch.device = torch.device('cpu'),
) -> dict[str, list[float]]:
    teacher.to(device)
    obs_m, obs_s = dataset.obs_mean.to(device), dataset.obs_std.to(device)
    tac_m, tac_s = dataset.tac_mean.to(device), dataset.tac_std.to(device)
    act_s = dataset.action_norm_stats[1].to(device).clamp(min = norm_eps)
    dim_w = _action_dim_weights(int(act_s.shape[-1]), jaw_action_indices, jaw_loss_weight, device)

    wrap = _SingleEnvSRTWrapper(env, train_seeds = train_seeds, phase_to_right_tool = phase_to_right_tool)
    mod = _SRTTeacherModule(teacher, temperature = temperature, obs_noise_std = obs_noise_std, prob_eps = prob_eps)

    def s_state_fn(obs, info, step):
        return dict(
            joint = (obs['joint_state'].float() - obs_m) / obs_s,
            tactile = (obs['tactile'].float() - tac_m) / tac_s,
        )

    def exp_act_fn(t_in, info, step):
        act, phase = expert_fn(env)
        return dict(
            actions = torch.tensor(act[None, None], dtype = torch.float32, device = device),
            phase = torch.tensor([phase], dtype = torch.long, device = device),
            is_corr = torch.zeros(1, dtype = torch.float32, device = device),
        )

    def loss_fn(s_out, t_out, label, info):
        act_l1 = (((s_out['actions'].mean - label['actions']).abs() / act_s) * dim_w).mean(dim = (-2, -1))
        ph_ce = F.cross_entropy(s_out['phase'].logits, label['phase'].long().reshape(-1), reduction = 'none')
        cr_bce = F.binary_cross_entropy(s_out['is_corr'].probs.clamp(prob_eps, 1.0 - prob_eps), label['is_corr'].float(), reduction = 'none')
        return act_l1 + phase_loss_weight * ph_ce + corrective_loss_weight * cr_bce

    opt = torch.optim.AdamW(teacher.parameters(), lr = lr, weight_decay = weight_decay)
    est = max(1, (pretrain_steps // batch_size + 1) * pretrain_epochs + sum(
        ((pretrain_steps + (c + 1) * collect_steps) // batch_size + 1) * epochs for c in range(cycles)
    ))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max = est, eta_min = lr * min_lr_scale)
    dist = DaggerDistiller(
        mod,
        env = wrap,
        teacher_action_fn = exp_act_fn,
        optimizer = opt,
        student_state_fn = s_state_fn,
        loss_fn = loss_fn,
        on_train_step = sched.step,
        buffer_size = max(min_buffer_size, pretrain_steps + cycles * collect_steps),
        batch_size = batch_size,
        epochs = epochs,
        max_grad_norm = max_grad_norm,
        device = device,
    )

    losses = []
    best_score, best_state = -float('inf'), None

    def _record(tag: str, st: dict, beta_str: str = ''):
        nonlocal best_score, best_state
        extra = ''
        if exists(eval_fn):
            score = float(eval_fn())
            extra = f' eval={score:.3f}'
            if score >= best_score:
                best_score = score
                best_state = copy.deepcopy(teacher.state_dict())
        print(f'      [{tag}] buf={st["buffer"]:4d}{beta_str} loss={st["loss"]:.4f} ep_succ={wrap.successful_episodes}/{wrap.completed_episodes}{extra}', flush = True)

    st = dist.pretrain(pretrain_steps, epochs = pretrain_epochs)
    losses.append(float(st['loss']))
    _record('teacher pretrain', st)

    for c in range(cycles):
        beta = max(0.0, beta_start * (1.0 - c / max(cycles - 1, 1))) if cycles > 1 else 0.0
        st = dist.step(collect_steps, epochs = epochs, sample = False, beta = beta, episode_level_beta = False, student_noise = student_noise)
        losses.append(float(st['loss']))
        _record(f'teacher cycle {c + 1}/{cycles}', st, f' beta={beta:.2f}')

    if exists(best_state):
        teacher.load_state_dict(best_state)
    teacher.eval()
    return {'loss': losses}

def distill_visuomotor_srt(
    student: SRT,
    teacher: SRT,
    asym_env: AsymmetricSRTEnv,
    *,
    student_stats: DemoDataset,
    teacher_stats: DemoDataset,
    privileged_slice: slice | None = None,
    pretrain_steps: int = 1050,
    pretrain_epochs: int = 8,
    cycles: int = 5,
    collect_steps: int = 450,
    epochs: int = 6,
    batch_size: int = 32,
    lr: float = 1e-3,
    hlp_lr_scale: float = 0.35,
    weight_decay: float = 1e-4,
    min_lr_scale: float = 0.05,
    max_grad_norm: float = 1.0,
    buffer_size: int = 3_600,
    temperature: float = 0.1,
    prob_eps: float = 1e-5,
    norm_eps: float = 1e-2,
    obs_noise_std: float = 0.005,
    feat_noise_std: float = 0.005,
    hlp_proprio_dim: int | None = None,
    hlp_tool_noise_std: float = 2.0,
    rep_align_weight: float = 0.5,
    aux_loss_weight: float = 0.5,
    hlp_aux_weight: float = 0.5,
    aux_num_pooled_tokens: int = 1,
    aux_heads: int = 4,
    aux_dim_head: int = 32,
    phase_loss_weight: float = 0.5,
    phase_kl_weight: float = 0.5,
    action_phase_weight_mix: float = 0.5,
    corrective_loss_weight: float = 0.25,
    jaw_action_indices: tuple[int, ...] = (9, 19),
    jaw_loss_weight: float = 2.5,
    phase_weight_prior: float = 10.0,
    phase_count_ema_decay: float = 0.98,
    phase_weight_range: tuple[float, float] = (0.5, 2.5),
    beta_start: float = 0.75,
    on_policy_cycles: int | None = None,
    student_noise: float = 0.015,
    on_policy_noise_scale: float = 0.25,
    device: torch.device = torch.device('cpu'),
) -> dict[str, list[float]]:
    assert isinstance(student.high_level_policy.accept_video_wrapper, AcceptVideoSwin), 'requires pretrained AcceptVideoSwin on student HLP'

    privileged_slice = default(privileged_slice, getattr(asym_env.env, 'privileged_state_slice', slice(24, None)))
    hlp_proprio_dim = default(hlp_proprio_dim, int(getattr(asym_env.env, 'proprio_base_dim', 20)))

    _freeze(teacher.to(device))
    student.to(device)
    ll_backbone = _freeze(student.low_level_policy.image_model)
    hl_backbone = _freeze(student.high_level_policy.accept_video_wrapper.model.image_net)

    s_obs_mean, s_obs_std = student_stats.obs_mean.to(device), student_stats.obs_std.to(device)
    s_tac_mean, s_tac_std = student_stats.tac_mean.to(device), student_stats.tac_std.to(device)
    t_obs_mean, t_obs_std = teacher_stats.obs_mean.to(device), teacher_stats.obs_std.to(device)
    t_tac_mean, t_tac_std = teacher_stats.tac_mean.to(device), teacher_stats.tac_std.to(device)
    action_std = student_stats.action_norm_stats[1].to(device).clamp(min = norm_eps)
    dim_weights = _action_dim_weights(int(action_std.shape[-1]), jaw_action_indices, jaw_loss_weight, device)

    aux_dim = int(teacher_stats.obs_mean[privileged_slice].numel())
    enc_dim = student.low_level_policy.dim
    hlp_dim = student.high_level_policy.dim
    aux_kw = dict(dim = enc_dim, num_pooled_tokens = aux_num_pooled_tokens, heads = aux_heads, dim_head = aux_dim_head)
    aux_head = AuxiliaryStateHead(enc_dim, aux_dim, dim_hidden = enc_dim, **aux_kw).to(device)
    hlp_aux_head = AuxiliaryStateHead(hlp_dim, aux_dim, dim_hidden = enc_dim * 2, **aux_kw).to(device)

    hlp_ctx_box: list[Tensor | None] = [None]
    hlp_aux_handle = student.high_level_policy.transformer.register_forward_hook(
        lambda _m, _inp, out: hlp_ctx_box.__setitem__(0, out)
    )

    @torch.no_grad()
    def student_state_fn(obs: dict[str, Tensor], info: dict, step: int) -> dict[str, Tensor]:
        ll_backbone.eval()
        hl_backbone.eval()
        vid = images_to_video_tensor(obs['images'], device = device)
        t = vid.shape[2]
        flat_imgs = rearrange(vid, 'b c t h w -> (b t) c h w')
        return dict(
            joint = (obs['joint_state'].float() - s_obs_mean) / s_obs_std,
            tactile = (obs['tactile'].float() - s_tac_mean) / s_tac_std,
            ll_feats = rearrange(ll_backbone(flat_imgs), '(b t) ... -> b t ...', t = t).half().view(torch.int16),
            hl_feats = rearrange(hl_backbone(flat_imgs), '(b t) ... -> b t ...', t = t).half().view(torch.int16),
        )

    def teacher_obs_fn(obs: dict[str, Tensor], info: dict, step: int) -> dict[str, Tensor]:
        return dict(
            joint = (obs['teacher_joint'].float() - t_obs_mean) / t_obs_std,
            tactile = (obs['teacher_tactile'].float() - t_tac_mean) / t_tac_std,
        )

    def aux_obs_fn(obs: dict[str, Tensor], info: dict, step: int) -> Tensor:
        return (obs['teacher_joint'].float()[:, privileged_slice] - t_obs_mean[privileged_slice]) / t_obs_std[privileged_slice]

    step_hist: dict[str, list[float]] = {'total': [], 'low_level': [], 'high_level': [], 'aux': []}
    n_phases = int(student.task_indexer.command_embeds.shape[0])
    phase_counts = torch.full((n_phases,), phase_weight_prior, device = device)
    pw_min, pw_max = phase_weight_range

    def aux_loss_fn(enc_tokens: Tensor, aux_target: Tensor) -> Tensor:
        loss = F.smooth_l1_loss(aux_head(enc_tokens), aux_target, reduction = 'none').mean(dim = -1)
        hl_ctx = hlp_ctx_box[0]
        if exists(hl_ctx):
            hlp_ctx_box[0] = None
            hl_loss = F.smooth_l1_loss(hlp_aux_head(hl_ctx), aux_target, reduction = 'none').mean(dim = -1)
            loss = (1.0 - hlp_aux_weight) * loss + hlp_aux_weight * hl_loss
        step_hist['aux'].append(float(loss.mean().detach().item()))
        return loss

    def srt_distill_loss_fn(student_out, teacher_out, label, info) -> Tensor:
        pred_a = student_out['actions'].mean
        targ_a = teacher_out['actions'].mean.detach() if exists(teacher_out) else label['actions'].detach()
        act_l1 = (((pred_a - targ_a).abs() / action_std) * dim_weights).mean(dim = (-2, -1))

        s_phase = student_out['phase']
        t_idx = label['phase'].long().reshape(s_phase.batch_shape)
        with torch.no_grad():
            bc = torch.bincount(t_idx.reshape(-1), minlength = n_phases).float()
            phase_counts.mul_(phase_count_ema_decay).add_(bc)
            inv_w = (phase_counts.mean() / phase_counts.clamp(min = 1.0)).sqrt().clamp(pw_min, pw_max)
            pw = inv_w[t_idx]
            pw = pw / pw.mean().clamp(min = prob_eps)

        phase_ce = F.cross_entropy(s_phase.logits, t_idx, reduction = 'none')
        phase_loss = (
            (1.0 - phase_kl_weight) * phase_ce + phase_kl_weight * kl_divergence(teacher_out['phase'], s_phase)
            if exists(teacher_out)
            else phase_ce
        )

        s_corr = student_out['is_corr'].probs.clamp(prob_eps, 1.0 - prob_eps)
        t_corr = teacher_out['is_corr'].probs.detach() if exists(teacher_out) else label['is_corr'].float().detach()
        corr_loss = F.binary_cross_entropy(s_corr, t_corr, reduction = 'none')

        act_w = (1.0 - action_phase_weight_mix) + action_phase_weight_mix * pw
        tot = act_w * act_l1 + phase_loss_weight * pw * phase_loss + corrective_loss_weight * corr_loss
        step_hist['low_level'].append(float(act_l1.mean().detach().item()))
        step_hist['high_level'].append(float(phase_loss.mean().detach().item()))
        step_hist['total'].append(float(tot.mean().detach().item()))
        return tot

    student_mod = _SRTStudentModule(
        student,
        temperature = temperature,
        obs_noise_std = obs_noise_std,
        feat_noise_std = feat_noise_std,
        prob_eps = prob_eps,
        hlp_proprio_dim = hlp_proprio_dim,
        hlp_tool_noise_std = hlp_tool_noise_std,
    )
    teacher_mod = _SRTTeacherModule(teacher, temperature = temperature, prob_eps = prob_eps)

    hlp_ids = {id(p) for p in student.high_level_policy.parameters() if p.requires_grad}
    hlp_params = [p for p in student.high_level_policy.parameters() if p.requires_grad]
    other_params = (
        [p for p in student.parameters() if p.requires_grad and id(p) not in hlp_ids]
        + list(aux_head.parameters())
        + list(hlp_aux_head.parameters())
    )
    optimizer = torch.optim.AdamW([
        {'params': other_params, 'lr': lr},
        {'params': hlp_params, 'lr': lr * hlp_lr_scale},
    ], weight_decay = weight_decay)

    est_batches = max(1, (pretrain_steps // batch_size + 1) * pretrain_epochs + sum(
        (min(buffer_size, pretrain_steps + (c + 1) * collect_steps) // batch_size + 1) * epochs for c in range(cycles)
    ))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max = est_batches, eta_min = lr * min_lr_scale)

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
        max_grad_norm = max_grad_norm,
        on_train_step = scheduler.step,
        device = device,
    )

    history: dict[str, list[float]] = {'total': [], 'low_level': [], 'high_level': [], 'alignment': [], 'aux': [], 'beta': []}
    prev_succ, prev_ep = 0, 0

    def _record(tag: str, stats: dict):
        nonlocal prev_succ, prev_ep
        bd = stats['loss_breakdown']
        pol = float(bd.policy) if exists(bd) else float(stats['loss'])
        ali = float(bd.alignment) if (exists(bd) and exists(bd.alignment)) else 0.0
        aux = float(bd.aux) if (exists(bd) and exists(bd.aux)) else 0.0
        tot = float(stats['loss'])
        beta = float(stats.get('beta', 1.0))
        d_succ = asym_env.successful_episodes - prev_succ
        d_ep = asym_env.completed_episodes - prev_ep
        prev_succ, prev_ep = asym_env.successful_episodes, asym_env.completed_episodes
        history['total'].append(tot)
        history['low_level'].append(pol)
        history['high_level'].append(ali)
        history['alignment'].append(ali)
        history['aux'].append(aux)
        history['beta'].append(beta)
        print(
            f'      [{tag}] buf={stats["buffer"]:4d} beta={beta:.2f} | '
            f'total={tot:.4f} policy={pol:.4f} align={ali:.4f} aux={aux:.4f} | '
            f'ep_succ={asym_env.successful_episodes}/{asym_env.completed_episodes} (+{d_succ}/{d_ep})',
            flush = True,
        )

    pre = distiller.pretrain(pretrain_steps, epochs = pretrain_epochs, return_loss_breakdown = True)
    _record('pretrain', pre)

    n_on_policy = _resolve_on_policy_cycles(cycles, on_policy_cycles)
    beta_denom = max(cycles - n_on_policy, 1)
    for cycle in range(cycles):
        beta = max(0.0, beta_start * (1.0 - cycle / beta_denom)) if cycles > 1 else 0.0
        cycle_noise = student_noise * (on_policy_noise_scale if beta == 0.0 else 1.0)
        stats = distiller.step(
            collect_steps,
            epochs = epochs,
            sample = False,
            beta = beta,
            episode_level_beta = False,
            student_noise = cycle_noise,
            return_loss_breakdown = True,
        )
        _record(f'cycle {cycle + 1}/{cycles}', stats)

    # remove training hooks so eval rollouts carry zero overhead
    hlp_aux_handle.remove()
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


def run_state_to_vision_distillation(
    *,
    make_env_fn: Callable[..., object],
    collect_demo_fn: Callable[[object, int], object],
    expert_fn: Callable[[object], tuple[np.ndarray, int]],
    rollout_fn: Callable[..., dict],
    task_commands: list[str],
    corrective_commands: list[str],
    task_embeds: Tensor,
    corrective_embeds: Tensor,
    phase_to_right_tool: dict[int, int] | None = None,
    out: str,
    prefix: str,
    eval_seeds: list[int],
    n_train_demos: int = 16,
    distill_seeds: list[int] | None = None,
    image_size: int = 224,
    dim: int = 96,
    depth: int = 2,
    freeze_image_model: bool = True,
    pad_left_jaw: float = 1.0,
    pad_right_jaw: float = -1.0,
    train_max_steps: int = 420,
    eval_max_steps: int = 420,
    pixel_eval_max_steps: int | None = None,
    teacher_ckpt: str | None = None,
    teacher_eval_weight: float | None = None,
    teacher_eval_train_seeds: int = 8,
    teacher_kwargs: dict | None = None,
    distill_kwargs: dict | None = None,
    format_seed_log: Callable[[dict], str] | None = None,
    seed: int = 0,
    train_device: torch.device = torch.device('cpu'),
    eval_device: torch.device = torch.device('cpu'),
) -> dict:
    """End-to-end privileged-state teacher -> visuomotor pixel student distillation & held-out evaluation."""
    cpu = torch.device('cpu')
    pixel_eval_max_steps = default(pixel_eval_max_steps, eval_max_steps)
    distill_seeds = default(distill_seeds, list(range(n_train_demos)))
    teacher_kwargs = default(teacher_kwargs, dict())
    distill_kwargs = default(distill_kwargs, dict())

    print(f'[1/4] Preparing privileged state SRT teacher ({n_train_demos} seeds, x_ppo.DaggerDistiller)...', flush = True)
    env_state = make_env_fn(obs_mode = 'state', max_steps = train_max_steps)
    env_state_eval = make_env_fn(obs_mode = 'state', max_steps = eval_max_steps)
    state_demos = [collect_demo_fn(env_state, s) for s in range(n_train_demos)]
    assert all(d.is_success for d in state_demos)

    teacher_ds = build_demo_dataset(state_demos, action_chunk_len = 1, pad_left_jaw = pad_left_jaw, pad_right_jaw = pad_right_jaw)
    pixel_stats = collect_pixel_norm_stats(env_state, state_demos, ref_action_stats = teacher_ds.action_norm_stats)

    shared_cfg = dict(
        task_commands = task_commands,
        corrective_commands = corrective_commands,
        task_embeds = task_embeds,
        corrective_embeds = corrective_embeds,
        dim = dim,
        encoder_depth = depth,
        decoder_depth = depth,
        action_chunk_len = 1,
        high_level_freq = 1,
        low_level_query_freq = 1,
        temporal_ensemble_k = None,
    )

    torch.manual_seed(seed)
    teacher = build_srt_policy(
        hierarchical = True,
        dim_joint = env_state.joint_dim,
        dim_tactile = env_state.tactile_dim,
        action_norm_stats = teacher_ds.action_norm_stats,
        use_vision = False,
        **shared_cfg,
    )
    if exists(teacher_ckpt) and os.path.exists(teacher_ckpt):
        teacher.load_state_dict(torch.load(teacher_ckpt, map_location = 'cpu'))
        print(f'      Loaded pretrained state teacher from {teacher_ckpt}', flush = True)
    else:
        eval_fn = None
        if exists(teacher_eval_weight):
            def eval_fn() -> float:
                ev = [rollout_fn(teacher, env_state_eval, teacher_ds, seed = s, max_steps = eval_max_steps, device = cpu) for s in eval_seeds]
                tr = [rollout_fn(teacher, env_state_eval, teacher_ds, seed = s, max_steps = eval_max_steps, device = cpu) for s in range(min(teacher_eval_train_seeds, n_train_demos))]
                return teacher_eval_weight * float(np.mean([r['is_success'] for r in ev])) + (1.0 - teacher_eval_weight) * float(np.mean([r['is_success'] for r in tr]))

        train_state_teacher_dagger(
            teacher,
            env_state,
            dataset = teacher_ds,
            expert_fn = expert_fn,
            train_seeds = list(range(n_train_demos)),
            phase_to_right_tool = phase_to_right_tool,
            eval_fn = eval_fn,
            device = cpu,
            **teacher_kwargs,
        )
        torch.save(teacher.state_dict(), os.path.join(out, f'{prefix}_teacher_ckpt.pt'))

    res_teacher = [rollout_fn(teacher, env_state_eval, teacher_ds, seed = s, max_steps = eval_max_steps, device = cpu) for s in eval_seeds]
    print(f'      Privileged state teacher held-out success: {sum(r["is_success"] for r in res_teacher)}/{len(res_teacher)}', flush = True)

    print(f'[2/4] Distilling visuomotor SRT student via x_ppo.DaggerDistiller (image_size={image_size}, device={train_device})...', flush = True)
    img_sz = (image_size, image_size)
    env_pixels = make_env_fn(obs_mode = 'pixels', max_steps = eval_max_steps, obs_image_size = img_sz)
    env_asym = make_env_fn(obs_mode = 'state_pixels', max_steps = train_max_steps, obs_image_size = img_sz)
    asym = AsymmetricSRTEnv(env_asym, train_seeds = distill_seeds, phase_to_right_tool = phase_to_right_tool)

    torch.manual_seed(seed)
    student = build_srt_policy(
        hierarchical = True,
        dim_joint = env_pixels.joint_dim,
        dim_tactile = env_pixels.tactile_dim,
        action_norm_stats = pixel_stats.action_norm_stats,
        use_vision = True,
        freeze_image_model = freeze_image_model,
        max_video_frames = max(4, len(env_pixels.camera_names)),
        **shared_cfg,
    )
    srt_hist = distill_visuomotor_srt(
        student,
        teacher,
        asym,
        student_stats = pixel_stats,
        teacher_stats = teacher_ds,
        device = train_device,
        **distill_kwargs,
    )
    student.to(eval_device)
    torch.save(student.state_dict(), os.path.join(out, f'{prefix}_srt_ckpt.pt'))

    print(f'[3/4] Evaluating distilled visuomotor student on pure pixels held-out anatomies (n={len(eval_seeds)})...', flush = True)
    heldout_demos = [collect_demo_fn(env_pixels, s) for s in eval_seeds]
    hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(student, heldout_demos, pixel_stats, device = eval_device)
    print(f'      Held-out HLP {len(task_commands)}-phase accuracy: {100.0 * hlp_acc:.1f}%', flush = True)

    print('[4/4] Running pure-pixel closed-loop held-out rollouts & rendering artifacts...', flush = True)
    student.low_level_query_freq, student.ensembler.k = 1, None
    res_ol = [
        rollout_fn(student, env_pixels, pixel_stats, seed = s, max_steps = pixel_eval_max_steps, device = eval_device, render = (i == 0), label = 'Distilled Visuomotor SRT')
        for i, s in enumerate(eval_seeds)
    ]
    if exists(format_seed_log):
        for r in res_ol:
            print(f'      {format_seed_log(r)}', flush = True)

    best = next((r for r in res_ol if r['is_success']), res_ol[0])
    if not best['frames']:
        student.low_level_query_freq, student.ensembler.k = 1, None
        best = rollout_fn(student, env_pixels, pixel_stats, seed = best['seed'], max_steps = pixel_eval_max_steps, device = eval_device, render = True, label = 'Distilled Visuomotor SRT')

    return dict(
        student = student,
        teacher = teacher,
        dataset = pixel_stats,
        srt_hist = srt_hist,
        flat_hist = {'low_level': srt_hist['aux']},
        hlp_acc = hlp_acc,
        hlp_gt = hlp_gt,
        hlp_pred = hlp_pred,
        results = {'State Teacher\n(Privileged)': res_teacher, 'Distilled SRT\n(Pixels Only)': res_ol},
        best = best,
    )
