"""Train & closed-loop evaluate hierarchical SRT on SuturingEnv knot tying."""

from __future__ import annotations

import json
import os
import time

import fire
import numpy as np
import torch

from SRT_H.SRT_H import SRT
from SRT_H.envs.common import (
    DemoDataset,
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    evaluate_hlp_accuracy,
    resolve_device,
    run_srt_rollout,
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


@torch.no_grad()
def run_closed_loop_rollout(
    model: SRT,
    env: SuturingEnv,
    dataset: DemoDataset,
    *,
    seed: int,
    max_steps: int = 290,
    device: torch.device = torch.device('cpu'),
    render: bool = False,
    render_stride: int = 2,
    label: str = 'SRT Autonomous',
) -> dict:
    def render_step(step: int, p_id: int, p_str: str, _tool, info: dict):
        return render_multiview_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
            f'{label} | Seed {seed} | Step {step:3d}',
            f'HLP[{p_id}]: {p_str}' if p_id >= 0 else f'Policy: {p_str}',
            f'Peak wraps: {info["peak_wraps"]:+.2f} | Tunnels: {info["telemetry"]["tunnel_warnings"]}',
        ])

    res = run_srt_rollout(
        model, env, dataset,
        seed = seed, seed_offset = 1000, max_steps = max_steps, device = device,
        render = render, render_stride = render_stride, render_step_fn = render_step,
    )
    last_info = res['info']
    kf = last_info.get('knot') or classify_knot(env.sim.suture_positions())
    if render:
        res['frames'].append(render_multiview_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
            f'{"SUCCESS" if res["is_success"] else "FAILED"}: {kf.knot_type} (|Delta(-1)|={kf.alexander_det})',
            f'Seed {seed} | Steps={res["steps"]} | Knot r={kf.knot_radius * 1000:.2f}mm | Tunnels={last_info["telemetry"]["tunnel_warnings"]}',
        ]))

    return {
        'seed': seed, 'is_success': res['is_success'], 'steps': res['steps'],
        'knot_type': kf.knot_type, 'alexander_det': int(kf.alexander_det),
        'knot_radius_mm': float(kf.knot_radius * 1000.0),
        'peak_wraps': float(last_info.get('peak_wraps', 0.0)),
        'tail_grasped': bool(last_info.get('tail_grasped', False)),
        'tunnel_warnings': int(last_info['telemetry']['tunnel_warnings']),
        'pred_phases': res['pred_phases'], 'frames': res['frames'],
    }


def main(
    out: str = 'srt_eval_out',
    obs_mode: str = 'state',
    image_size: int = 224,
    freeze_image_model: bool = True,
    n_train_demos: int = 20,
    n_eval_seeds: int = 8,
    train_steps: int = 1200,
    batch_size: int = 64,
    lr: float = 6e-4,
    dim: int = 128,
    chunk_len: int = 8,
    ensemble_k: float = 0.05,
    jaw_oversample: float = 0.0,
    randomize_scale: float = 0.0025,
    device: str = 'cpu',
):
    os.makedirs(out, exist_ok = True)
    train_dev = resolve_device(device)
    eval_dev = train_dev if obs_mode != 'state' else torch.device('cpu')
    use_vision = obs_mode in ('pixels', 'state_pixels')
    t0 = time.perf_counter()

    env = SuturingEnv(
        task = 'knot_tying', target_knot = 'overhand', randomize_scale = randomize_scale, max_steps = 320,
        obs_mode = obs_mode, obs_image_size = (image_size, image_size),
    )
    train_demos = [collect_knot_tie_demo(env, seed = s, randomize_scale = randomize_scale) for s in range(n_train_demos)]
    assert all(d.is_success for d in train_demos)
    eval_seeds = [100 + i for i in range(n_eval_seeds)]
    heldout_demos = [collect_knot_tie_demo(env, seed = s, randomize_scale = randomize_scale) for s in eval_seeds]

    dataset = build_demo_dataset(train_demos, action_chunk_len = chunk_len)
    task_embeds = build_orthogonal_command_embeds(len(KNOT_TIE_PHASES), dim = 64, seed = 42)
    corr_embeds = build_orthogonal_command_embeds(len(CORRECTIVE_COMMANDS), dim = 64, seed = 99)

    common_cfg = dict(
        dim_joint = env.joint_dim, dim_tactile = env.tactile_dim, action_norm_stats = dataset.action_norm_stats,
        task_commands = KNOT_TIE_PHASES, corrective_commands = CORRECTIVE_COMMANDS,
        task_embeds = task_embeds, corrective_embeds = corr_embeds,
        dim = dim, action_chunk_len = chunk_len, high_level_freq = 2, low_level_query_freq = 1, temporal_ensemble_k = ensemble_k,
        use_vision = use_vision, freeze_image_model = freeze_image_model, max_video_frames = max(4, len(env.camera_names)),
    )

    torch.manual_seed(0)
    srt = build_srt_policy(hierarchical = True, **common_cfg)
    srt_hist = train_srt_policy(srt, dataset, hierarchical = True, steps = train_steps, batch_size = batch_size, lr = lr, jaw_oversample = jaw_oversample, seed = 0, device = train_dev)
    srt.to(eval_dev)
    torch.save(srt.state_dict(), os.path.join(out, 'srt_ckpt.pt'))
    hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(srt, heldout_demos, dataset, device = eval_dev)

    torch.manual_seed(0)
    flat = build_srt_policy(hierarchical = False, **common_cfg)
    flat_hist = train_srt_policy(flat, dataset, hierarchical = False, steps = train_steps, batch_size = batch_size, lr = lr, jaw_oversample = jaw_oversample, seed = 0, device = train_dev)
    flat.to(eval_dev)
    torch.save(flat.state_dict(), os.path.join(out, 'flat_ckpt.pt'))

    srt.low_level_query_freq, srt.ensembler.k = 1, ensemble_k
    res_ens = [run_closed_loop_rollout(srt, env, dataset, seed = s, device = eval_dev, render = (i == 0), label = 'Hierarchical SRT') for i, s in enumerate(eval_seeds)]
    srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
    res_ol = [run_closed_loop_rollout(srt, env, dataset, seed = s, device = eval_dev) for s in eval_seeds]
    srt.low_level_query_freq, srt.ensembler.k = 1, None
    res_rec = [run_closed_loop_rollout(srt, env, dataset, seed = s, device = eval_dev) for s in eval_seeds]
    res_flat = [run_closed_loop_rollout(flat, env, dataset, seed = s, device = eval_dev) for s in eval_seeds]

    results = {'SRT\nEnsembled': res_ens, 'SRT\nOpen-Loop': res_ol, 'SRT\nNo-Ensemble': res_rec, 'Flat ACT\nEnsembled': res_flat}
    best = next((r for r in res_ens if r['is_success']), res_ens[0])
    if not best['frames']:
        srt.low_level_query_freq, srt.ensembler.k = 1, ensemble_k
        best = run_closed_loop_rollout(srt, env, dataset, seed = best['seed'], device = eval_dev, render = True, label = 'Hierarchical SRT')

    frames, pred_ph = best['frames'], best['pred_phases']
    save_video(frames, os.path.join(out, 'srt_autonomous_knot.mp4'), fps = 24)
    pick, caps = [], []
    short = ['Position working end', 'Wrap around barrel', 'Advance to short tail', 'Grasp short tail', 'Draw through & cinch', 'Release jaws']
    for pt, fr in [(0, 0.35), (1, 0.55), (2, 0.55), (3, 0.5), (4, 0.72)]:
        idxs = [k for k, ph in enumerate(pred_ph) if ph == pt]
        st_i = idxs[int(fr * (len(idxs) - 1))] if idxs else int((pt / 5.0) * (len(frames) - 1)) * 2
        pick.append(min(st_i // 2, len(frames) - 2))
        caps.append(f'Step {st_i:3d} | HLP[{pt}]: {short[pt]}')
    pick.append(len(frames) - 1)
    caps.append(f'Final (Step {len(pred_ph)}): {best["knot_type"]} (det={best["alexander_det"]}, r={best["knot_radius_mm"]:.1f}mm)')
    save_storyboard([frames[i] for i in pick], caps, os.path.join(out, 'srt_autonomous_knot_storyboard.png'), cols = 3)

    save_eval_comparison_figure(
        results, srt_hist, flat_hist, hlp_acc, hlp_gt, hlp_pred,
        phase_labels = PHASE_SHORT, ylabel = 'Closed-Loop Knot Success (%)',
        title_left = 'Held-Out Unseen Seeds (n=8)\nPost-Release Verified Overhand',
        title_mid = 'HighLevelPolicy Phase Tracking', title_right = 'Hierarchical SRT Training Convergence',
        path = os.path.join(out, 'srt_eval_comparison.png'),
    )
    with open(os.path.join(out, 'srt_eval_report.json'), 'w') as f:
        json.dump({
            'heldout_hlp_phase_accuracy': float(hlp_acc),
            'modes': {k.replace('\n', ' '): {'success_count': int(sum(r['is_success'] for r in rows)), 'total': len(rows)} for k, rows in results.items()},
            'elapsed_sec': float(time.perf_counter() - t0),
        }, f, indent = 2)
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {out}')


if __name__ == '__main__':
    fire.Fire(main)
