"""Shared dataset, visuomotor encoders, model builder, trainer, HLP evaluator, and plotting for SRT-H envs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from einops import rearrange
from torch import Tensor, nn
from torch.nn import Module

from SRT_H.SRT_H import ACT, AcceptVideoSwin, EfficientNetImageModel, HighLevelPolicy, SRT, compute_action_norm_stats

TokenFn = Callable[[Tensor, Tensor, int], Tensor]

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def resolve_device(device: str) -> torch.device:
    if device != 'auto':
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device('cuda')
    if torch.backends.mps.is_available():
        return torch.device('mps')
    return torch.device('cpu')

def images_to_video_tensor(images: np.ndarray | Tensor, device: torch.device | None = None) -> Tensor:
    """Convert `(v, h, w, 3)` or `(b, v, h, w, 3)` uint8/float images to `(b, 3, v, h, w)` float32 in `[0, 1]`."""
    t = torch.as_tensor(images)
    if t.ndim == 4:
        t = rearrange(t, 'v h w c -> 1 v h w c')
    scale = (1.0 / 255.0) if t.dtype == torch.uint8 else 1.0
    if exists(device):
        t = t.to(device, non_blocking = True)
    return rearrange(t.float() * scale, 'b v h w c -> b c v h w').contiguous()

def model_uses_vision(model: SRT, dataset: DemoDataset | None = None, obs: dict | None = None) -> bool:
    if exists(dataset) and exists(dataset.images):
        return True
    img_model = model.low_level_policy.image_model
    has_encoder = exists(img_model) and not isinstance(img_model, nn.Identity)
    return has_encoder and (not exists(obs) or 'images' in obs)

def act_from_obs(
    model: SRT,
    obs: dict[str, np.ndarray],
    dataset: DemoDataset,
    token_fn: TokenFn | None = None,
    *,
    dim: int = 128,
    device: torch.device = torch.device('cpu'),
):
    """Single-step inference helper supporting both visuomotor (`video`) and state-token policies."""
    s_t, tac_t = dataset.normalize(obs['joint_state'], obs['tactile'], device)
    s_t, tac_t = s_t.unsqueeze(0), tac_t.unsqueeze(0)
    obs_kw = (
        dict(video = images_to_video_tensor(obs['images'], device = device))
        if model_uses_vision(model, dataset, obs)
        else dict(state_tokens = token_fn(s_t, tac_t, dim))
    )
    return model.act(**obs_kw, joint_state = s_t, tactile_input = tac_t.unsqueeze(1), return_info = True)


@dataclass
class DemoDataset:
    states: Tensor
    tactiles: Tensor
    action_chunks: Tensor
    phase_ids: Tensor
    jaw_flip_indices: np.ndarray
    obs_mean: Tensor
    obs_std: Tensor
    tac_mean: Tensor
    tac_std: Tensor
    action_norm_stats: Tensor
    images: Tensor | None = None  # optional compact uint8 (N, V, H, W, 3)
    ll_feats: Tensor | None = None  # optional cached frozen EfficientNet features (N, V, P, D)
    hl_feats: Tensor | None = None  # optional cached frozen Swin-T features (N, V, P, D)

    def normalize(self, joint: np.ndarray, tactile: np.ndarray, device: torch.device) -> tuple[Tensor, Tensor]:
        s = ((torch.tensor(joint, dtype = torch.float32) - self.obs_mean) / self.obs_std).to(device)
        t = ((torch.tensor(tactile, dtype = torch.float32) - self.tac_mean) / self.tac_std).to(device)
        return s, t


def build_demo_dataset(
    demos: list,
    action_chunk_len: int = 8,
    *,
    pad_left_jaw: float = 1.0,
    pad_right_jaw: float = 1.0,
    ref_stats: DemoDataset | None = None,
) -> DemoDataset:
    all_s = np.concatenate([d.states for d in demos], axis = 0)
    all_t = np.concatenate([d.tactiles for d in demos], axis = 0)
    all_a = np.concatenate([d.actions for d in demos], axis = 0)
    has_images = all(exists(getattr(d, 'images', None)) for d in demos)

    if exists(ref_stats):
        obs_mean, obs_std = ref_stats.obs_mean, ref_stats.obs_std
        tac_mean, tac_std = ref_stats.tac_mean, ref_stats.tac_std
        action_norm_stats = ref_stats.action_norm_stats
    else:
        obs_mean = torch.tensor(all_s.mean(axis = 0), dtype = torch.float32)
        obs_std = torch.tensor(np.maximum(all_s.std(axis = 0), 1e-2), dtype = torch.float32)
        tac_mean = torch.tensor(all_t.mean(axis = 0), dtype = torch.float32)
        tac_std = torch.tensor(np.maximum(all_t.std(axis = 0), 1e-2), dtype = torch.float32)
        action_norm_stats = compute_action_norm_stats(torch.tensor(all_a, dtype = torch.float32), eps = 1e-2)

    pad = np.array([
        0, 0, 0, 1, 0, 0, 0, 1, 0, pad_left_jaw,
        0, 0, 0, 1, 0, 0, 0, 1, 0, pad_right_jaw,
    ], dtype = np.float32)

    chunks, s_list, t_list, p_list, jaw_flips, img_list = [], [], [], [], [], []
    g_idx = 0
    for d in demos:
        T = len(d.actions)
        for i in range(T):
            end = i + action_chunk_len
            ch = d.actions[i:end] if end <= T else np.concatenate([d.actions[i:T], np.repeat(pad[None, :], end - T, axis = 0)], axis = 0)
            if np.ptp(ch[:, 9]) > 0.5 or np.ptp(ch[:, 19]) > 0.5:
                jaw_flips.append(g_idx)
            s_list.append(d.states[i])
            t_list.append(d.tactiles[i])
            if has_images:
                img_list.append(d.images[i])
            chunks.append(ch)
            p_list.append(d.phase_ids[i])
            g_idx += 1

    images = torch.from_numpy(np.asarray(img_list, dtype = np.uint8)) if has_images else None
    ll_feats = hl_feats = None
    if exists(ref_stats) and exists(images) and exists(ref_stats.images):
        n_ref = len(ref_stats.images)
        if len(images) >= n_ref and torch.equal(images[:n_ref], ref_stats.images):
            ll_feats, hl_feats = ref_stats.ll_feats, ref_stats.hl_feats

    return DemoDataset(
        states = (torch.tensor(np.asarray(s_list), dtype = torch.float32) - obs_mean) / obs_std,
        tactiles = (torch.tensor(np.asarray(t_list), dtype = torch.float32) - tac_mean) / tac_std,
        action_chunks = torch.tensor(np.asarray(chunks), dtype = torch.float32),
        phase_ids = torch.tensor(np.asarray(p_list), dtype = torch.long),
        jaw_flip_indices = np.asarray(jaw_flips, dtype = np.int64),
        obs_mean = obs_mean,
        obs_std = obs_std,
        tac_mean = tac_mean,
        tac_std = tac_std,
        action_norm_stats = action_norm_stats,
        images = images,
        ll_feats = ll_feats,
        hl_feats = hl_feats,
    )


def build_srt_policy(
    *,
    hierarchical: bool,
    dim_joint: int,
    dim_tactile: int,
    action_norm_stats: Tensor,
    task_commands: list[str],
    corrective_commands: list[str],
    task_embeds: Tensor,
    corrective_embeds: Tensor,
    dim: int = 128,
    encoder_depth: int = 3,
    decoder_depth: int = 3,
    heads: int = 4,
    dim_head: int = 32,
    action_chunk_len: int = 8,
    high_level_freq: int = 2,
    low_level_query_freq: int = 1,
    temporal_ensemble_k: float | None = 0.05,
    use_vision: bool = False,
    image_model: Module | None = None,
    video_encoder: Module | None = None,
    freeze_image_model: bool = True,
    max_video_frames: int = 8,
    flow_policy: bool = False,
    use_freq_aware_fm: bool = False,
    video_moss_kwargs: dict | None = None,
) -> SRT:
    dim_lang = task_embeds.shape[-1]

    if use_vision:
        image_model = image_model if exists(image_model) else EfficientNetImageModel()
        image_model_dim = getattr(image_model, 'dim', dim)
        if freeze_image_model:
            for p in image_model.parameters():
                p.requires_grad_(False)
    else:
        image_model = nn.Identity()
        image_model_dim = dim

    low_level = ACT(
        dim = dim,
        dim_joint_state = dim_joint,
        dim_action = 20,
        dim_style_vector = 16,
        action_chunk_len = action_chunk_len,
        dim_tactile_input = dim_tactile,
        dim_lang_condition = dim_lang if hierarchical else None,
        action_norm_stats = action_norm_stats,
        image_model = image_model,
        image_model_dim_emb = image_model_dim,
        freeze_image_model = freeze_image_model if use_vision else True,
        max_num_image_frames = max_video_frames,
        dropout_video_frame_prob = 0.03 if use_vision else 0.0,
        video_moss_kwargs = video_moss_kwargs if use_vision else None,
        flow_policy = flow_policy,
        use_freq_aware_fm = use_freq_aware_fm,
        xm_candidates = 1,
        encoder_depth = encoder_depth,
        decoder_depth = decoder_depth,
        encoder_kwargs = dict(rotary_pos_emb = True) if use_vision else dict(),
        heads = heads,
        dim_head = dim_head,
        tactile_self_attn_depth = 1,
        tactile_image_fusion_cross_attn_depth = 1,
    )

    if not hierarchical:
        return SRT(low_level_policy = low_level, low_level_query_freq = low_level_query_freq, temporal_ensemble_k = temporal_ensemble_k)

    hlp_dim = dim
    if use_vision:
        if not exists(video_encoder):
            video_encoder = AcceptVideoSwin(max_time_seq_len = max_video_frames)
        hlp_dim = getattr(video_encoder, 'dim', 768 if isinstance(video_encoder, AcceptVideoSwin) else dim)

    high_level = HighLevelPolicy(
        dim_language_embed = dim_lang,
        transformer = dict(dim = hlp_dim, depth = 1 if use_vision else 2, heads = heads, attn_dim_head = dim_head, ff_mult = 2 if use_vision else 4),
        video_encoder = video_encoder if use_vision else None,
        use_video_encoder = use_vision,
        dim_joint_state = dim_joint,
        dim_tactile_input = dim_tactile,
        attn_pool_heads = heads,
        attn_pool_dim_head = dim_head,
    )

    return SRT(
        low_level_policy = low_level,
        high_level_policy = high_level,
        task_commands = task_commands,
        corrective_commands = corrective_commands,
        task_command_embeds = task_embeds,
        corrective_command_embeds = corrective_embeds,
        use_faiss = False,
        high_level_freq = high_level_freq,
        low_level_query_freq = low_level_query_freq,
        temporal_ensemble_k = temporal_ensemble_k,
    )


@torch.no_grad()
def _precompute_frozen_feats(
    image_net: Module,
    images_cpu: Tensor,
    device: torch.device,
    cached: Tensor | None = None,
    chunk: int = 16,
) -> Tensor:
    start0 = len(cached) if exists(cached) else 0
    if start0 >= len(images_cpu):
        return cached[:len(images_cpu)]
    image_net.eval()
    feats = [cached] if start0 > 0 else []
    for start in range(start0, len(images_cpu), chunk):
        vid = images_to_video_tensor(images_cpu[start:start + chunk], device = device)
        t = vid.shape[2]
        out = image_net(rearrange(vid, 'b c t h w -> (b t) c h w'))
        feats.append(rearrange(out, '(b t) ... -> b t ...', t = t).half().cpu())
    return torch.cat(feats, dim = 0)


def train_srt_policy(
    model: SRT,
    dataset: DemoDataset,
    token_fn: TokenFn | None = None,
    *,
    hierarchical: bool,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 6e-4,
    obs_noise_std: float = 0.015,
    pixel_jitter_std: float = 0.02,
    dim: int = 128,
    jaw_oversample: float = 0.20,
    cache_frozen_vision: bool = True,
    seed: int = 0,
    device: torch.device = torch.device('cpu'),
) -> dict[str, list[float]]:
    use_vision = exists(dataset.images)
    assert use_vision or exists(token_fn), 'pass `token_fn` for state-only datasets or provide `dataset.images` for visuomotor training'

    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device).train()

    states = dataset.states.to(device)
    tactiles = dataset.tactiles.to(device)
    chunks = dataset.action_chunks.to(device)
    phases = dataset.phase_ids.to(device)
    images_cpu = dataset.images  # keep uint8 on CPU to save VRAM/memory
    n_samples = len(states)

    # Pre-extract exact frozen EfficientNet / Swin-T features once to avoid re-encoding identical frames every step
    ll_feats = hl_feats = None
    can_cache_ll = (
        use_vision
        and cache_frozen_vision
        and model.low_level_policy.freeze_image_model
        and not exists(model.low_level_policy.accept_video_wrapper.moss)
    )
    can_cache_hl = (
        not hierarchical
        or (
            can_cache_ll
            and exists(model.high_level_policy)
            and isinstance(model.high_level_policy.accept_video_wrapper, AcceptVideoSwin)
        )
    )
    if can_cache_ll and can_cache_hl:
        reuse_ll = isinstance(model.low_level_policy.image_model, EfficientNetImageModel)
        ll_feats = _precompute_frozen_feats(model.low_level_policy.image_model, images_cpu, device, cached = dataset.ll_feats if reuse_ll else None)
        if reuse_ll:
            dataset.ll_feats = ll_feats
        if hierarchical:
            swin_net = model.high_level_policy.accept_video_wrapper.model.image_net
            for p in swin_net.parameters():
                p.requires_grad_(False)
            hl_feats = _precompute_frozen_feats(swin_net, images_cpu, device, cached = dataset.hl_feats)
            dataset.hl_feats = hl_feats

    phases_np = dataset.phase_ids.numpy()
    n_phases = int(phases_np.max()) + 1
    phase_pools = [np.where(phases_np == p)[0] for p in range(n_phases)]
    valid_phases = [p for p in range(n_phases) if len(phase_pools[p]) > 0]
    jaw_pool = dataset.jaw_flip_indices if len(dataset.jaw_flip_indices) > 0 else np.arange(n_samples)
    rng = np.random.default_rng(seed)

    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr = lr, weight_decay = 1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max = max(steps, 1), eta_min = lr * 0.05)

    n_jaw = int(batch_size * jaw_oversample) if len(dataset.jaw_flip_indices) > 0 else 0
    n_unif = (batch_size - n_jaw) // 2
    n_bal = batch_size - n_jaw - n_unif
    history: dict[str, list[float]] = {'total': [], 'low_level': [], 'high_level': []}
    log_every = max(steps // 4, 1) if (use_vision and steps >= 100) else 0

    for step_idx in range(1, steps + 1):
        parts = [
            rng.integers(0, n_samples, size = n_unif),
            np.fromiter((phase_pools[p][rng.integers(0, len(phase_pools[p]))] for p in rng.choice(valid_phases, size = n_bal)), dtype = np.int64, count = n_bal),
        ]
        if n_jaw > 0:
            parts.append(jaw_pool[rng.integers(0, len(jaw_pool), size = n_jaw)])
        idx_np = np.concatenate(parts)
        idx = torch.from_numpy(idx_np).to(device)

        s_b, t_b, a_b, p_b = states[idx], tactiles[idx], chunks[idx], phases[idx]
        if obs_noise_std > 0.0:
            s_b = s_b + torch.randn_like(s_b) * obs_noise_std
            t_b = t_b + torch.randn_like(t_b) * obs_noise_std

        kwargs: dict = dict(joint_state = s_b, tactile_input = t_b.unsqueeze(1), actions = a_b, return_loss_breakdown = True)
        if exists(ll_feats):
            ll_f = ll_feats[idx_np].to(device = device, dtype = torch.float32)
            if pixel_jitter_std > 0.0:
                ll_f = ll_f + torch.randn_like(ll_f) * pixel_jitter_std
            ll_wrap = model.low_level_policy.accept_video_wrapper
            if ll_wrap.add_time_pos_emb:
                ll_f = ll_f + rearrange(ll_wrap.pos_emb[:ll_f.shape[1]], 't d -> 1 t 1 d')
            kwargs['state_tokens'] = rearrange(model.low_level_policy.to_state_tokens(ll_f), 'b t n d -> b (t n) d')
            if exists(hl_feats):
                hl_f = hl_feats[idx_np].to(device = device, dtype = torch.float32)
                if pixel_jitter_std > 0.0:
                    hl_f = hl_f + torch.randn_like(hl_f) * pixel_jitter_std
                hl_wrap = model.high_level_policy.accept_video_wrapper.model
                if hl_wrap.add_time_pos_emb:
                    hl_f = hl_f + rearrange(hl_wrap.pos_emb[:hl_f.shape[1]], 't d -> 1 t 1 d')
                kwargs['high_level_state_tokens'] = rearrange(hl_f, 'b t n d -> b (t n) d')
        elif use_vision:
            vid_b = images_to_video_tensor(images_cpu[idx_np], device = device)
            if pixel_jitter_std > 0.0:
                vid_b = (vid_b + torch.randn_like(vid_b) * pixel_jitter_std).clamp_(0.0, 1.0)
            kwargs['video'] = vid_b
        else:
            kwargs['state_tokens'] = token_fn(s_b, t_b, dim)

        if hierarchical:
            kwargs.update(task_labels = p_b, is_corrective_labels = torch.zeros(batch_size, dtype = torch.long, device = device), temperature = 0.1)

        opt.zero_grad()
        loss, brk = model(**kwargs)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()

        history['total'].append(float(loss.item()))
        history['low_level'].append(float(brk.low_level.item()))
        history['high_level'].append(float(brk.high_level.item()) if hierarchical else 0.0)
        if log_every and (step_idx == 1 or step_idx % log_every == 0 or step_idx == steps):
            print(f'      step {step_idx:4d}/{steps} | LL={history["low_level"][-1]:.4f} HL={history["high_level"][-1]:.4f}', flush = True)

    model.eval()
    return history


@torch.no_grad()
def evaluate_hlp_accuracy(
    model: SRT,
    demos: list,
    dataset: DemoDataset,
    token_fn: TokenFn | None = None,
    *,
    dim: int = 128,
    batch_size: int = 64,
    device: torch.device = torch.device('cpu'),
) -> tuple[float, list[int], list[int]]:
    model.eval()
    use_vision = model_uses_vision(model, dataset)
    eff_bs = min(batch_size, 8) if use_vision else batch_size
    correct, total = 0, 0
    sample_gt, sample_pred = [], []
    for d_idx, demo in enumerate(demos):
        s_all, t_all = dataset.normalize(demo.states, demo.tactiles, device)
        n = len(s_all)
        preds_chunks = []
        for start in range(0, n, eff_bs):
            end = min(n, start + eff_bs)
            s, t = s_all[start:end], t_all[start:end]
            obs_kw = (
                dict(video = images_to_video_tensor(demo.images[start:end], device = device))
                if use_vision
                else dict(state_tokens = token_fn(s, t, dim))
            )
            cmd = model.predict_command(**obs_kw, joint_state = s, tactile_input = t.unsqueeze(1), snap_to_index = True)
            preds_chunks.append(cmd.task_indices.cpu().numpy())
        preds = np.concatenate(preds_chunks, axis = 0)
        gt = demo.phase_ids
        correct += int(np.sum(preds == gt))
        total += len(gt)
        if d_idx == 0:
            sample_gt, sample_pred = gt.tolist(), preds.tolist()
    return correct / max(total, 1), sample_gt, sample_pred


def save_eval_comparison_figure(
    results_by_mode: dict[str, list[dict]],
    srt_history: dict[str, list[float]],
    flat_history: dict[str, list[float]],
    hlp_acc: float,
    hlp_gt: list[int],
    hlp_pred: list[int],
    *,
    phase_labels: list[str],
    ylabel: str,
    title_left: str,
    title_mid: str,
    title_right: str,
    path: str,
    loss_labels: tuple[str, str, str] = ('SRT ACT (DETR + FiLM)', 'SRT HighLevelPolicy', 'Flat ACT (No Language)'),
):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 3, figsize = (15.8, 4.7), dpi = 160)
    fig.patch.set_facecolor('white')

    ax = axes[0]
    modes = list(results_by_mode.keys())
    rates = [100.0 * np.mean([r['is_success'] for r in results_by_mode[m]]) for m in modes]
    counts = [f"{sum(r['is_success'] for r in results_by_mode[m])}/{len(results_by_mode[m])}" for m in modes]
    colors = ['#2563eb', '#0ea5e9', '#64748b', '#ef4444']
    bars = ax.bar(range(len(modes)), rates, color = colors[:len(modes)], width = 0.58, edgecolor = '#1e293b', linewidth = 0.8)
    for bar, rate, cnt in zip(bars, rates, counts):
        ax.text(bar.get_x() + bar.get_width() / 2.0, rate + 3.0, f'{rate:.0f}%\n({cnt})', ha = 'center', va = 'bottom', fontsize = 9.0, fontweight = 'bold', color = '#0f172a')
    ax.set_xticks(range(len(modes)))
    ax.set_xticklabels(modes, fontsize = 8.0)
    ax.set_ylim(0, 122)
    ax.set_ylabel(ylabel, fontsize = 10)
    ax.set_title(title_left, fontsize = 10.2, fontweight = 'bold')
    ax.grid(axis = 'y', alpha = 0.25)

    ax = axes[1]
    t = np.arange(len(hlp_gt))
    ax.step(t, hlp_gt, where = 'post', color = '#0f172a', lw = 2.2, label = 'Ground-Truth Phase')
    ax.step(t, hlp_pred, where = 'post', color = '#2563eb', lw = 1.6, ls = '--', alpha = 0.92, label = 'SRT HighLevelPolicy')
    ax.set_yticks(range(len(phase_labels)))
    ax.set_yticklabels(phase_labels, fontsize = 7.8)
    ax.set_xlabel('Environment Timestep', fontsize = 10)
    ax.set_title(f'{title_mid}\nHeld-Out Accuracy = {100.0 * hlp_acc:.1f}%', fontsize = 10.2, fontweight = 'bold')
    ax.legend(loc = 'lower right', fontsize = 8.2)
    ax.grid(alpha = 0.25)

    ax = axes[2]
    smooth = lambda x, w = 15: np.convolve(np.asarray(x, dtype = np.float64), np.ones(w) / w, mode = 'valid') if len(x) >= w else np.asarray(x, dtype = np.float64)
    ax.plot(smooth(srt_history['low_level']), color = '#2563eb', lw = 2.0, label = loss_labels[0])
    ax.plot(smooth(srt_history['high_level']), color = '#f97316', lw = 1.8, label = loss_labels[1])
    ax.plot(smooth(flat_history['low_level']), color = '#64748b', lw = 1.6, ls = '--', label = loss_labels[2])
    ax.set_yscale('log')
    ax.set_xlabel('Optimizer Step', fontsize = 10)
    ax.set_ylabel('Training Loss (log scale)', fontsize = 10)
    ax.set_title(title_right, fontsize = 10.2, fontweight = 'bold')
    ax.legend(loc = 'upper right', fontsize = 8.2)
    ax.grid(alpha = 0.25)

    fig.tight_layout()
    fig.savefig(path, dpi = 160)
    plt.close(fig)
