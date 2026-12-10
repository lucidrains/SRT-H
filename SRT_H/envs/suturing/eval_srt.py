"""Train & closed-loop evaluate hierarchical SRT on SuturingEnv knot tying."""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from torch import Tensor

from SRT_H.SRT_H import SRT
from SRT_H.envs.common import (
    DemoDataset,
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    evaluate_hlp_accuracy,
    save_eval_comparison_figure,
    save_storyboard,
    save_video,
    train_srt_policy,
)
from SRT_H.envs.suturing.env import SuturingEnv
from SRT_H.envs.suturing.render import render_multiview_quad
from SRT_H.envs.suturing.teachers import KNOT_TIE_PHASES, collect_knot_tie_demo
from SRT_H.envs.suturing.topology import classify_knot

CORRECTIVE_COMMANDS: list[str] = [
    'reposition right driver jaws onto short tail tip',
    're-tension suture wrap smoothly around barrel',
]

PHASE_SHORT = ['0: Position', '1: Wrap 1x', '2: Approach', '3: Grasp', '4: Cinch', '5: Release']


def obs_to_state_tokens(norm_joint: Tensor, norm_tactile: Tensor, dim: int = 128) -> Tensor:
    """Pack surgical drivers & 8 suture keypoints into 10 spatial tokens `(B, 10, dim)`."""
    b, device, dtype = norm_joint.shape[0], norm_joint.device, norm_joint.dtype
    kpts = norm_joint[:, 22:46].view(b, 8, 3)
    tail_rel, glob_tac = norm_joint[:, 46:49], norm_tactile[:, 12:18]
    arc_s = torch.linspace(-1.0, 1.0, 8, device = device, dtype = dtype).view(1, 8, 1).expand(b, 8, 1)
    kp_feat = torch.cat([kpts, kpts - norm_joint[:, 0:3].unsqueeze(1), kpts - norm_joint[:, 11:14].unsqueeze(1), arc_s, glob_tac.unsqueeze(1).expand(b, 8, 6)], dim = -1)

    tokens = torch.zeros((b, 10, dim), device = device, dtype = dtype)
    t0 = torch.cat([norm_joint[:, 0:11], norm_tactile[:, 0:6], glob_tac, tail_rel], dim = -1)
    t1 = torch.cat([norm_joint[:, 11:22], norm_tactile[:, 6:12], glob_tac, tail_rel], dim = -1)
    tokens[:, 0, :t0.shape[-1]] = t0; tokens[:, 0, dim - 10] = 1.0
    tokens[:, 1, :t1.shape[-1]] = t1; tokens[:, 1, dim - 9] = 1.0
    tokens[:, 2:10, :kp_feat.shape[-1]] = kp_feat
    for i in range(8):
        tokens[:, 2 + i, dim - 8 + i] = 1.0
    return tokens


@torch.no_grad()
def run_closed_loop_rollout(
    model: SRT,
    env: SuturingEnv,
    dataset: DemoDataset,
    *,
    seed: int,
    dim: int = 128,
    max_steps: int = 290,
    device: torch.device = torch.device('cpu'),
    render: bool = False,
    render_stride: int = 2,
    label: str = 'SRT Autonomous',
) -> dict:
    model.eval()
    model.reset_rollout()
    torch.manual_seed(seed + 1000)

    obs, last_info = env.reset(seed = seed)
    frames, pred_phases, is_success, step = [], [], False, 0

    for step in range(max_steps):
        s_t, tac_t = dataset.normalize(obs['joint_state'], obs['tactile'], device)
        s_t, tac_t = s_t.unsqueeze(0), tac_t.unsqueeze(0)
        act_t, act_info = model.act(
            joint_state = s_t,
            state_tokens = obs_to_state_tokens(s_t, tac_t, dim),
            tactile_input = tac_t.unsqueeze(1),
            return_info = True,
        )
        cmd = act_info['command']
        p_id = int(cmd.task_indices[0].item()) if (cmd is not None and cmd.task_indices is not None) else -1
        p_str = cmd.commands[0] if p_id >= 0 else 'flat ACT (no language command)'
        pred_phases.append(p_id)

        obs, _r, term, trunc, last_info = env.step(act_t[0].cpu().numpy().astype(np.float32))
        if render and (step % render_stride == 0):
            frames.append(render_multiview_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
                f'{label} | Seed {seed} | Step {step:3d}',
                f'HLP[{p_id}]: {p_str}' if p_id >= 0 else f'Policy: {p_str}',
                f'Wraps: {obs["tactile"][16]:+.2f} (peak {last_info["peak_wraps"]:+.2f}) | Tunnels: {last_info["telemetry"]["tunnel_warnings"]}',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    kf = last_info.get('knot') or classify_knot(env.sim.suture_positions())
    if render:
        frames.append(render_multiview_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
            f'{"SUCCESS" if is_success else "FAILED"}: {kf.knot_type} (|Delta(-1)|={kf.alexander_det})',
            f'Seed {seed} | Steps={step + 1} | Knot r={kf.knot_radius * 1000:.2f}mm | Tunnels={last_info["telemetry"]["tunnel_warnings"]}',
        ]))

    return {
        'seed': seed, 'is_success': is_success, 'steps': step + 1,
        'knot_type': kf.knot_type, 'alexander_det': int(kf.alexander_det),
        'knot_radius_mm': float(kf.knot_radius * 1000.0),
        'peak_wraps': float(last_info.get('peak_wraps', 0.0)),
        'tail_grasped': bool(last_info.get('tail_grasped', False)),
        'tunnel_warnings': int(last_info['telemetry']['tunnel_warnings']),
        'pred_phases': pred_phases, 'frames': frames,
    }


def main():
    p = argparse.ArgumentParser(description = 'Train & evaluate hierarchical SRT on SuturingEnv')
    p.add_argument('--out', type = str, default = 'srt_eval_out')
    p.add_argument('--n-train-demos', type = int, default = 20)
    p.add_argument('--n-eval-seeds', type = int, default = 8)
    p.add_argument('--train-steps', type = int, default = 1200)
    p.add_argument('--batch-size', type = int, default = 64)
    p.add_argument('--lr', type = float, default = 6e-4)
    p.add_argument('--dim', type = int, default = 128)
    p.add_argument('--chunk-len', type = int, default = 8)
    p.add_argument('--randomize-scale', type = float, default = 0.0025)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok = True)
    train_dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    eval_dev = torch.device('cpu')
    t0 = time.perf_counter()

    env = SuturingEnv(task = 'knot_tying', target_knot = 'overhand', randomize_scale = args.randomize_scale, max_steps = 320)
    train_demos = [collect_knot_tie_demo(env, seed = s, randomize_scale = args.randomize_scale) for s in range(args.n_train_demos)]
    assert all(d.is_success for d in train_demos)
    eval_seeds = [100 + i for i in range(args.n_eval_seeds)]
    heldout_demos = [collect_knot_tie_demo(env, seed = s, randomize_scale = args.randomize_scale) for s in eval_seeds]

    dataset = build_demo_dataset(train_demos, action_chunk_len = args.chunk_len)
    task_embeds = build_orthogonal_command_embeds(len(KNOT_TIE_PHASES), dim = 64, seed = 42)
    corr_embeds = build_orthogonal_command_embeds(len(CORRECTIVE_COMMANDS), dim = 64, seed = 99)

    common_cfg = dict(
        dim_joint = 49, dim_tactile = 18, action_norm_stats = dataset.action_norm_stats,
        task_commands = KNOT_TIE_PHASES, corrective_commands = CORRECTIVE_COMMANDS,
        task_embeds = task_embeds, corrective_embeds = corr_embeds,
        dim = args.dim, action_chunk_len = args.chunk_len, high_level_freq = 2, low_level_query_freq = 1, temporal_ensemble_k = 0.05,
    )

    torch.manual_seed(0)
    srt = build_srt_policy(hierarchical = True, **common_cfg)
    srt_hist = train_srt_policy(srt, dataset, obs_to_state_tokens, hierarchical = True, steps = args.train_steps, batch_size = args.batch_size, lr = args.lr, dim = args.dim, jaw_oversample = 0.0, seed = 0, device = train_dev)
    srt.to(eval_dev)
    torch.save(srt.state_dict(), os.path.join(args.out, 'srt_ckpt.pt'))
    hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(srt, heldout_demos, dataset, obs_to_state_tokens, dim = args.dim, device = eval_dev)

    torch.manual_seed(0)
    flat = build_srt_policy(hierarchical = False, **common_cfg)
    flat_hist = train_srt_policy(flat, dataset, obs_to_state_tokens, hierarchical = False, steps = args.train_steps, batch_size = args.batch_size, lr = args.lr, dim = args.dim, jaw_oversample = 0.0, seed = 0, device = train_dev)
    flat.to(eval_dev)
    torch.save(flat.state_dict(), os.path.join(args.out, 'flat_ckpt.pt'))

    srt.low_level_query_freq, srt.ensembler.k = 1, 0.05
    res_ens = [run_closed_loop_rollout(srt, env, dataset, seed = s, dim = args.dim, render = (i == 0), label = 'Hierarchical SRT') for i, s in enumerate(eval_seeds)]
    srt.low_level_query_freq, srt.ensembler.k = args.chunk_len, None
    res_ol = [run_closed_loop_rollout(srt, env, dataset, seed = s, dim = args.dim) for s in eval_seeds]
    srt.low_level_query_freq, srt.ensembler.k = 1, None
    res_rec = [run_closed_loop_rollout(srt, env, dataset, seed = s, dim = args.dim) for s in eval_seeds]
    res_flat = [run_closed_loop_rollout(flat, env, dataset, seed = s, dim = args.dim) for s in eval_seeds]

    results = {'SRT\nEnsembled': res_ens, 'SRT\nOpen-Loop': res_ol, 'SRT\nNo-Ensemble': res_rec, 'Flat ACT\nEnsembled': res_flat}
    best = next((r for r in res_ens if r['is_success']), res_ens[0])
    if not best['frames']:
        srt.low_level_query_freq, srt.ensembler.k = 1, 0.05
        best = run_closed_loop_rollout(srt, env, dataset, seed = best['seed'], dim = args.dim, render = True, label = 'Hierarchical SRT')

    frames, pred_ph = best['frames'], best['pred_phases']
    save_video(frames, os.path.join(args.out, 'srt_autonomous_knot.mp4'), fps = 24)
    pick, caps = [], []
    short = ['Position working end', 'Wrap around barrel', 'Advance to short tail', 'Grasp short tail', 'Draw through & cinch', 'Release jaws']
    for pt, fr in [(0, 0.35), (1, 0.55), (2, 0.55), (3, 0.5), (4, 0.72)]:
        idxs = [k for k, ph in enumerate(pred_ph) if ph == pt]
        st_i = idxs[int(fr * (len(idxs) - 1))] if idxs else int((pt / 5.0) * (len(frames) - 1)) * 2
        pick.append(min(st_i // 2, len(frames) - 2))
        caps.append(f'Step {st_i:3d} | HLP[{pt}]: {short[pt]}')
    pick.append(len(frames) - 1)
    caps.append(f'Final (Step {len(pred_ph)}): {best["knot_type"]} (det={best["alexander_det"]}, r={best["knot_radius_mm"]:.1f}mm)')
    save_storyboard([frames[i] for i in pick], caps, os.path.join(args.out, 'srt_autonomous_knot_storyboard.png'), cols = 3)

    save_eval_comparison_figure(
        results, srt_hist, flat_hist, hlp_acc, hlp_gt, hlp_pred,
        phase_labels = PHASE_SHORT, ylabel = 'Closed-Loop Knot Success (%)',
        title_left = 'Held-Out Unseen Seeds (n=8)\nPost-Release Verified Overhand',
        title_mid = 'HighLevelPolicy Phase Tracking', title_right = 'Hierarchical SRT Training Convergence',
        path = os.path.join(args.out, 'srt_eval_comparison.png'),
    )
    with open(os.path.join(args.out, 'srt_eval_report.json'), 'w') as f:
        json.dump({
            'heldout_hlp_phase_accuracy': float(hlp_acc),
            'modes': {k.replace('\n', ' '): {'success_count': int(sum(r['is_success'] for r in rows)), 'total': len(rows)} for k, rows in results.items()},
            'elapsed_sec': float(time.perf_counter() - t0),
        }, f, indent = 2)
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {args.out}')


if __name__ == '__main__':
    main()
