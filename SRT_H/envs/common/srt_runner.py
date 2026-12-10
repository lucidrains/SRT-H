"""Shared dataset, model builder, trainer, HLP evaluator, and plotting for SRT-H envs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
import torch
from torch import Tensor

from SRT_H.SRT_H import ACT, HighLevelPolicy, SRT, compute_action_norm_stats

TokenFn = Callable[[Tensor, Tensor, int], Tensor]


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

    if ref_stats is not None:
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

    chunks, s_list, t_list, p_list, jaw_flips = [], [], [], [], []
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
            chunks.append(ch)
            p_list.append(d.phase_ids[i])
            g_idx += 1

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
) -> SRT:
    dim_lang = task_embeds.shape[-1]
    low_level = ACT(
        dim = dim,
        dim_joint_state = dim_joint,
        dim_action = 20,
        dim_style_vector = 16,
        action_chunk_len = action_chunk_len,
        dim_tactile_input = dim_tactile,
        dim_lang_condition = dim_lang if hierarchical else None,
        action_norm_stats = action_norm_stats,
        image_model = torch.nn.Identity(),
        image_model_dim_emb = dim,
        flow_policy = False,
        use_freq_aware_fm = False,
        xm_candidates = 1,
        encoder_depth = encoder_depth,
        decoder_depth = decoder_depth,
        heads = heads,
        dim_head = dim_head,
        tactile_self_attn_depth = 1,
        tactile_image_fusion_cross_attn_depth = 1,
    )

    if not hierarchical:
        return SRT(low_level_policy = low_level, low_level_query_freq = low_level_query_freq, temporal_ensemble_k = temporal_ensemble_k)

    high_level = HighLevelPolicy(
        dim_language_embed = dim_lang,
        transformer = dict(dim = dim, depth = 2, heads = heads, attn_dim_head = dim_head),
        use_video_encoder = False,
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


def train_srt_policy(
    model: SRT,
    dataset: DemoDataset,
    token_fn: TokenFn,
    *,
    hierarchical: bool,
    steps: int = 1200,
    batch_size: int = 64,
    lr: float = 6e-4,
    obs_noise_std: float = 0.015,
    dim: int = 128,
    jaw_oversample: float = 0.20,
    seed: int = 0,
    device: torch.device = torch.device('cpu'),
) -> dict[str, list[float]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model.to(device).train()

    states = dataset.states.to(device)
    tactiles = dataset.tactiles.to(device)
    chunks = dataset.action_chunks.to(device)
    phases = dataset.phase_ids.to(device)
    n_samples = len(states)

    phases_np = dataset.phase_ids.numpy()
    n_phases = int(phases_np.max()) + 1
    phase_pools = [np.where(phases_np == p)[0] for p in range(n_phases)]
    jaw_pool = dataset.jaw_flip_indices if len(dataset.jaw_flip_indices) > 0 else np.arange(n_samples)
    rng = np.random.default_rng(seed)

    opt = torch.optim.AdamW(model.parameters(), lr = lr, weight_decay = 1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max = steps, eta_min = lr * 0.05)

    n_jaw = int(batch_size * jaw_oversample) if len(dataset.jaw_flip_indices) > 0 else 0
    n_unif = (batch_size - n_jaw) // 2
    n_bal = batch_size - n_jaw - n_unif
    history: dict[str, list[float]] = {'total': [], 'low_level': [], 'high_level': []}

    for _ in range(steps):
        parts = [
            rng.integers(0, n_samples, size = n_unif),
            np.fromiter((phase_pools[p][rng.integers(0, len(phase_pools[p]))] for p in rng.integers(0, n_phases, size = n_bal)), dtype = np.int64, count = n_bal),
        ]
        if n_jaw > 0:
            parts.append(jaw_pool[rng.integers(0, len(jaw_pool), size = n_jaw)])
        idx = torch.from_numpy(np.concatenate(parts)).to(device)

        s_b, t_b, a_b, p_b = states[idx], tactiles[idx], chunks[idx], phases[idx]
        if obs_noise_std > 0.0:
            s_b = s_b + torch.randn_like(s_b) * obs_noise_std
            t_b = t_b + torch.randn_like(t_b) * obs_noise_std

        kwargs = dict(joint_state = s_b, state_tokens = token_fn(s_b, t_b, dim), tactile_input = t_b.unsqueeze(1), actions = a_b, return_loss_breakdown = True)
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

    model.eval()
    return history


@torch.no_grad()
def evaluate_hlp_accuracy(
    model: SRT,
    demos: list,
    dataset: DemoDataset,
    token_fn: TokenFn,
    *,
    dim: int = 128,
    device: torch.device = torch.device('cpu'),
) -> tuple[float, list[int], list[int]]:
    model.eval()
    correct, total = 0, 0
    sample_gt, sample_pred = [], []
    for d_idx, demo in enumerate(demos):
        s, t = dataset.normalize(demo.states, demo.tactiles, device)
        cmd = model.predict_command(state_tokens = token_fn(s, t, dim), joint_state = s, tactile_input = t.unsqueeze(1), snap_to_index = True)
        preds = cmd.task_indices.cpu().numpy()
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
    ax.plot(smooth(srt_history['low_level']), color = '#2563eb', lw = 2.0, label = 'SRT ACT (DETR + FiLM)')
    ax.plot(smooth(srt_history['high_level']), color = '#f97316', lw = 1.8, label = 'SRT HighLevelPolicy')
    ax.plot(smooth(flat_history['low_level']), color = '#64748b', lw = 1.6, ls = '--', label = 'Flat ACT (No Language)')
    ax.set_yscale('log')
    ax.set_xlabel('Optimizer Step', fontsize = 10)
    ax.set_ylabel('Training Loss (log scale)', fontsize = 10)
    ax.set_title(title_right, fontsize = 10.2, fontweight = 'bold')
    ax.legend(loc = 'upper right', fontsize = 8.2)
    ax.grid(alpha = 0.25)

    fig.tight_layout()
    fig.savefig(path, dpi = 160)
    plt.close(fig)
