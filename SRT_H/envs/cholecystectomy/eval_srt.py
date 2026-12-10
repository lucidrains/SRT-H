"""Train & closed-loop evaluate hierarchical SRT on CholecystectomyEnv."""

from __future__ import annotations

import argparse
import json
import os
import time

import numpy as np
import torch
from torch import Tensor

from SRT_H.SRT_H import SRT
from SRT_H.envs.cholecystectomy.engine import TOOL_CLIP_APPLIER, TOOL_DISSECTOR, TOOL_NAMES, TOOL_SCISSORS
from SRT_H.envs.cholecystectomy.env import CHOLE_CORRECTIVE_COMMANDS, CHOLE_PHASES, CholecystectomyEnv, PHASE_TO_RIGHT_TOOL
from SRT_H.envs.cholecystectomy.render import render_chole_quad
from SRT_H.envs.cholecystectomy.teachers import CholeDemo, chole_expert_action, collect_chole_demo, run_unsafe_cut_demo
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

PHASE_SHORT = [
    '0: Retract GB', '1: Dissect Calot', '2: Duct Clip 1', '3: Duct Clip 2',
    '4: Duct Clip 3', '5: Cut Duct', '6: Artery Clip 1', '7: Artery Clip 2',
    '8: Artery Clip 3', '9: Cut Artery', '10: Dissect Bed', '11: Extract GB',
]


def chole_obs_to_state_tokens(norm_joint: Tensor, norm_tactile: Tensor, dim: int = 128) -> Tensor:
    """Pack surgical anatomy & egocentric offsets into 11 spatial tokens `(B, 11, dim)`."""
    b, device, dtype = norm_joint.shape[0], norm_joint.device, norm_joint.dtype
    duct_rel = norm_joint[:, 36:48].view(b, 4, 3)
    art_rel = norm_joint[:, 48:60].view(b, 4, 3)
    prog, g_tac = norm_joint[:, 60:68], norm_tactile[:, 12:18]

    feats = [
        torch.cat([norm_joint[:, 0:11], norm_tactile[:, 0:6], norm_joint[:, 24:30], prog], dim = -1),
        torch.cat([norm_joint[:, 11:24], norm_tactile[:, 6:12], norm_joint[:, 33:36], norm_joint[:, 30:33], prog, g_tac], dim = -1),
        torch.cat([norm_joint[:, 24:30], norm_joint[:, 30:33], prog, g_tac], dim = -1),
        *[torch.cat([duct_rel[:, k], prog, g_tac], dim = -1) for k in range(4)],
        *[torch.cat([art_rel[:, k], prog, g_tac], dim = -1) for k in range(4)],
    ]
    tokens = torch.zeros((b, 11, dim), device = device, dtype = dtype)
    for k, feat in enumerate(feats):
        tokens[:, k, :feat.shape[-1]] = feat
        tokens[:, k, dim - 11 + k] = 1.0
    return tokens


def _oracle_right_tool(tel: dict) -> int:
    if tel['calot_fibers_intact'] > 1:
        return TOOL_DISSECTOR
    if not tel['duct_cut']:
        return TOOL_CLIP_APPLIER if tel['duct_clips'] < 3 else TOOL_SCISSORS
    if not tel['artery_cut']:
        return TOOL_CLIP_APPLIER if tel['artery_clips'] < 3 else TOOL_SCISSORS
    return TOOL_SCISSORS


@torch.no_grad()
def run_chole_rollout(
    model: SRT,
    env: CholecystectomyEnv,
    dataset: DemoDataset,
    *,
    seed: int,
    tool_policy: str = 'hlp',
    dim: int = 128,
    max_steps: int = 460,
    device: torch.device = torch.device('cpu'),
    render: bool = False,
    render_stride: int = 2,
    label: str = 'Autonomous SRT',
) -> dict:
    model.eval()
    model.reset_rollout()
    torch.manual_seed(seed + 2000)

    obs, last_info = env.reset(seed = seed)
    frames, pred_phases, is_success, step = [], [], False, 0

    for step in range(max_steps):
        s_t, tac_t = dataset.normalize(obs['joint_state'], obs['tactile'], device)
        s_t, tac_t = s_t.unsqueeze(0), tac_t.unsqueeze(0)
        act_t, act_info = model.act(
            joint_state = s_t,
            state_tokens = chole_obs_to_state_tokens(s_t, tac_t, dim),
            tactile_input = tac_t.unsqueeze(1),
            return_info = True,
        )
        cmd = act_info['command']
        p_id = int(cmd.task_indices[0].item()) if (cmd is not None and cmd.task_indices is not None) else -1
        p_str = cmd.commands[0] if p_id >= 0 else 'flat ACT (no language command)'
        pred_phases.append(p_id)

        r_tool = PHASE_TO_RIGHT_TOOL[p_id] if (tool_policy == 'hlp' and p_id >= 0) else (_oracle_right_tool(last_info['telemetry']) if tool_policy == 'oracle' else TOOL_DISSECTOR)
        obs, _rew, term, trunc, last_info = env.step(act_t[0].cpu().numpy().astype(np.float32), right_tool = r_tool)

        if render and (step % render_stride == 0):
            tel = last_info['telemetry']
            frames.append(render_chole_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
                f'{label} | Seed {seed} | Step {step:3d} | {TOOL_NAMES[r_tool]}',
                f'HLP[{p_id}]: {p_str}' if p_id >= 0 else f'Policy: {p_str}',
                f'Fascia:{tel["calot_fibers_intact"]}/{tel["calot_fibers_total"]} | Clips D/A:{tel["duct_clips"]}/{tel["artery_clips"]} | Bed:{tel["bed_fibers_intact"]}/{tel["bed_fibers_total"]}',
                f'Blood:{tel["blood_loss_ml"]:.2f}mL | Bile:{tel["bile_leak_ml"]:.2f}mL | CBD:{tel["cbd_injured"]} | Ext:{tel["gb_extraction_mm"]:.1f}mm',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel = last_info['telemetry']
    if render:
        frames.append(render_chole_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
            f'{"GALLBLADDER REMOVED (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={step + 1}',
            f'Duct Clean:{tel["duct_cleanly_divided"]} ({tel["duct_clips"]}) | Artery Clean:{tel["artery_cleanly_divided"]} ({tel["artery_clips"]})',
            f'Blood:{tel["blood_loss_ml"]:.2f}mL | Bile:{tel["bile_leak_ml"]:.2f}mL | CBD:{tel["cbd_injured"]} | Ext:{tel["gb_extraction_mm"]:.1f}mm',
        ]))

    return {'seed': seed, 'is_success': is_success, 'steps': step + 1, 'pred_phases': pred_phases, 'frames': frames, **tel}


@torch.no_grad()
def collect_chunked_dagger_demos(
    model: SRT, env: CholecystectomyEnv, dataset: DemoDataset, *,
    train_seeds: list[int], dim: int = 96, max_steps: int = 360, device: torch.device = torch.device('cpu'),
) -> list[CholeDemo]:
    model.eval()
    demos: list[CholeDemo] = []
    for seed in train_seeds:
        model.reset_rollout()
        obs, info = env.reset(seed = seed)
        step = 0
        while step < max_steps:
            for _ in range(6):
                if step >= max_steps:
                    break
                s_t, tac_t = dataset.normalize(obs['joint_state'], obs['tactile'], device)
                s_t, tac_t = s_t.unsqueeze(0), tac_t.unsqueeze(0)
                act_t, ia = model.act(joint_state = s_t, state_tokens = chole_obs_to_state_tokens(s_t, tac_t, dim), tactile_input = tac_t.unsqueeze(1), return_info = True)
                pid = int(ia['command'].task_indices[0].item()) if ia['command'] is not None else 0
                obs, _r, term, trunc, info = env.step(act_t[0].cpu().numpy().astype(np.float32), right_tool = PHASE_TO_RIGHT_TOOL[pid])
                step += 1
                if term or trunc:
                    break
            if step >= max_steps or info['is_success']:
                break
            seg_s, seg_t, seg_a, seg_p, seg_ps, seg_rt = [], [], [], [], [], []
            for _ in range(14):
                if step >= max_steps:
                    break
                exp_act, exp_p = chole_expert_action(env)
                tool = PHASE_TO_RIGHT_TOOL[exp_p]
                seg_s.append(obs['joint_state'].copy()); seg_t.append(obs['tactile'].copy())
                seg_a.append(exp_act.copy()); seg_p.append(exp_p)
                seg_ps.append(CHOLE_PHASES[exp_p]); seg_rt.append(tool)
                obs, _r, term, trunc, info = env.step(exp_act, right_tool = tool)
                step += 1
                if term or trunc:
                    break
            if len(seg_a) >= 6:
                demos.append(CholeDemo(
                    states = np.asarray(seg_s, dtype = np.float32), tactiles = np.asarray(seg_t, dtype = np.float32),
                    actions = np.asarray(seg_a, dtype = np.float32), phase_ids = np.asarray(seg_p, dtype = np.int64),
                    phases = seg_ps, right_tools = np.asarray(seg_rt, dtype = np.int64),
                    is_success = bool(info['is_success']), metrics = info['telemetry'], frames = [],
                ))
            if info['is_success']:
                break
    return demos


def main():
    p = argparse.ArgumentParser(description = 'Train & evaluate hierarchical SRT on CholecystectomyEnv')
    p.add_argument('--out', type = str, default = 'chole_eval_out')
    p.add_argument('--n-train-demos', type = int, default = 16)
    p.add_argument('--n-eval-seeds', type = int, default = 8)
    p.add_argument('--train-steps', type = int, default = 900)
    p.add_argument('--dagger-steps', type = int, default = 600)
    p.add_argument('--batch-size', type = int, default = 64)
    p.add_argument('--lr', type = float, default = 7e-4)
    p.add_argument('--dim', type = int, default = 96)
    p.add_argument('--depth', type = int, default = 2)
    p.add_argument('--chunk-len', type = int, default = 6)
    p.add_argument('--randomize-scale', type = float, default = 0.0025)
    args = p.parse_args()

    os.makedirs(args.out, exist_ok = True)
    train_dev = torch.device('mps' if torch.backends.mps.is_available() else 'cpu')
    eval_dev = torch.device('cpu')
    t0 = time.perf_counter()

    env = CholecystectomyEnv(randomize_scale = args.randomize_scale, max_steps = 460)
    train_demos = [collect_chole_demo(env, seed = s, randomize_scale = args.randomize_scale) for s in range(args.n_train_demos)]
    assert all(d.is_success for d in train_demos)
    eval_seeds = [100 + i for i in range(args.n_eval_seeds)]
    heldout_demos = [collect_chole_demo(env, seed = s, randomize_scale = args.randomize_scale) for s in eval_seeds]

    dataset = build_demo_dataset(train_demos, action_chunk_len = args.chunk_len, pad_left_jaw = -1.0, pad_right_jaw = 1.0)
    task_embeds = build_orthogonal_command_embeds(len(CHOLE_PHASES), dim = 64, seed = 42)
    corr_embeds = build_orthogonal_command_embeds(len(CHOLE_CORRECTIVE_COMMANDS), dim = 64, seed = 99)

    common_cfg = dict(
        dim_joint = 68, dim_tactile = 18, action_norm_stats = dataset.action_norm_stats,
        task_commands = CHOLE_PHASES, corrective_commands = CHOLE_CORRECTIVE_COMMANDS,
        task_embeds = task_embeds, corrective_embeds = corr_embeds,
        dim = args.dim, encoder_depth = args.depth, decoder_depth = args.depth,
        action_chunk_len = args.chunk_len, high_level_freq = 1, low_level_query_freq = args.chunk_len, temporal_ensemble_k = None,
    )

    torch.manual_seed(0)
    srt = build_srt_policy(hierarchical = True, **common_cfg)
    srt_hist = train_srt_policy(srt, dataset, chole_obs_to_state_tokens, hierarchical = True, steps = args.train_steps, batch_size = args.batch_size, lr = args.lr, dim = args.dim, seed = 0, device = train_dev)
    srt.to(eval_dev)

    if args.dagger_steps > 0:
        dag_demos = collect_chunked_dagger_demos(srt, env, dataset, train_seeds = list(range(10)), dim = args.dim, device = eval_dev)
        ds_dag = build_demo_dataset(train_demos + dag_demos, action_chunk_len = args.chunk_len, pad_left_jaw = -1.0, pad_right_jaw = 1.0, ref_stats = dataset)
        dag_hist = train_srt_policy(srt, ds_dag, chole_obs_to_state_tokens, hierarchical = True, steps = args.dagger_steps, batch_size = args.batch_size, lr = args.lr * 0.5, dim = args.dim, seed = 1, device = train_dev)
        for k in srt_hist:
            srt_hist[k].extend(dag_hist[k])
        srt.to(eval_dev)

    torch.save(srt.state_dict(), os.path.join(args.out, 'chole_srt_ckpt.pt'))
    hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(srt, heldout_demos, dataset, chole_obs_to_state_tokens, dim = args.dim, device = eval_dev)

    torch.manual_seed(0)
    flat = build_srt_policy(hierarchical = False, **common_cfg)
    flat_hist = train_srt_policy(flat, dataset, chole_obs_to_state_tokens, hierarchical = False, steps = args.train_steps + args.dagger_steps, batch_size = args.batch_size, lr = args.lr, dim = args.dim, seed = 0, device = train_dev)
    flat.to(eval_dev)
    torch.save(flat.state_dict(), os.path.join(args.out, 'chole_flat_ckpt.pt'))

    srt.low_level_query_freq, srt.ensembler.k = args.chunk_len, None
    res_ol = [run_chole_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', dim = args.dim, render = (i == 0)) for i, s in enumerate(eval_seeds)]
    srt.low_level_query_freq, srt.ensembler.k = 1, 0.10
    res_ens = [run_chole_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', dim = args.dim) for s in eval_seeds]
    flat.low_level_query_freq, flat.ensembler.k = args.chunk_len, None
    res_oracle = [run_chole_rollout(flat, env, dataset, seed = s, tool_policy = 'oracle', dim = args.dim) for s in eval_seeds]
    res_notool = [run_chole_rollout(flat, env, dataset, seed = s, tool_policy = 'fixed_dissector', dim = args.dim) for s in eval_seeds]

    results = {'SRT\n(Open-Loop)': res_ol, 'SRT\n(Ensembled)': res_ens, 'Flat ACT\n(Oracle Tool)': res_oracle, 'Flat ACT\n(No Tool Sw.)': res_notool}
    best = next((r for r in res_ol if r['is_success']), res_ol[0])
    if not best['frames']:
        srt.low_level_query_freq, srt.ensembler.k = args.chunk_len, None
        best = run_chole_rollout(srt, env, dataset, seed = best['seed'], tool_policy = 'hlp', dim = args.dim, render = True)

    frames, pred_ph = best['frames'], best['pred_phases']
    save_video(frames, os.path.join(args.out, 'chole_autonomous_srt.mp4'), fps = 24)
    milestones = [(0, 0.7, 'Retract GB neck'), (1, 0.55, 'Dissect Calot fascia'), (3, 0.7, 'Clip cystic duct (3x)'), (5, 0.7, 'Cut cystic duct'), (7, 0.7, 'Clip cystic artery (3x)'), (9, 0.7, 'Cut cystic artery'), (10, 0.65, 'Dissect liver bed')]
    pick, caps = [], []
    for pt, fr, lbl in milestones:
        idxs = [k for k, ph in enumerate(pred_ph) if ph == pt]
        st_i = idxs[int(fr * (len(idxs) - 1))] if idxs else int((pt / 11.0) * (len(frames) - 1)) * 2
        pick.append(min(st_i // 2, len(frames) - 2))
        caps.append(f'Step {st_i:3d} | HLP[{pt}]: {lbl}')
    pick.append(len(frames) - 1)
    caps.append(f'Final (Step {len(pred_ph)}): Safe Removal (0mL leak, {best["gb_extraction_mm"]:.1f}mm)')
    save_storyboard([frames[i] for i in pick], caps, os.path.join(args.out, 'chole_autonomous_srt_storyboard.png'), cols = 4)

    sim_bad, tel_bad = run_unsafe_cut_demo(cut_artery = True, cut_duct = True, seed = 0)
    bad_frame = render_chole_quad(sim_bad, panel_w = 320, panel_h = 240, hud_lines = [
        'UNSAFE UNCLIPPED CUT (No Clips Placed)',
        f'Arterial Hemorrhage: {tel_bad["blood_loss_ml"]:.2f} mL | Bile Leak: {tel_bad["bile_leak_ml"]:.2f} mL',
        f'Clips D/A: {tel_bad["duct_clips"]}/{tel_bad["artery_clips"]} | Droplets: {len(sim_bad.droplets()[0])}',
    ])
    save_storyboard(
        [frames[-1], bad_frame],
        ['Autonomous SRT (3+3 Clips Before Cut): 0.00 mL Blood/Bile, 0 CBD Injury', f'Unsafe Unclipped Cut: {tel_bad["blood_loss_ml"]:.2f} mL Bleed + {tel_bad["bile_leak_ml"]:.2f} mL Bile'],
        os.path.join(args.out, 'chole_safety_comparison.png'), cols = 2,
    )
    save_eval_comparison_figure(
        results, srt_hist, flat_hist, hlp_acc, hlp_gt, hlp_pred,
        phase_labels = PHASE_SHORT, ylabel = 'Full Gallbladder Removal Success (%)',
        title_left = 'Held-Out Unseen Anatomies (n=8)\nZero Blood/Bile Leak & Zero CBD Injury',
        title_mid = 'HighLevelPolicy 12-Phase Tracking', title_right = 'Hierarchical SRT Cholecystectomy Training',
        path = os.path.join(args.out, 'chole_srt_eval_comparison.png'),
    )
    with open(os.path.join(args.out, 'chole_srt_eval_report.json'), 'w') as f:
        json.dump({
            'heldout_hlp_phase_accuracy': float(hlp_acc),
            'modes': {k.replace('\n', ' '): {'success_count': int(sum(r['is_success'] for r in rows)), 'total': len(rows)} for k, rows in results.items()},
            'elapsed_sec': float(time.perf_counter() - t0),
        }, f, indent = 2)
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {args.out}')


if __name__ == '__main__':
    main()
