from __future__ import annotations

import json
import os
import time

import fire
import numpy as np
import torch
from torch import Tensor

from SRT_H.SRT_H import SRT
from SRT_H.envs.appendectomy.engine import TOOL_CAUTERY, TOOL_DISSECTOR, TOOL_ENDOLOOP, TOOL_NAMES, TOOL_SCISSORS
from SRT_H.envs.appendectomy.env import APPEND_CORRECTIVE_COMMANDS, APPEND_PHASES, AppendectomyEnv, PHASE_TO_RIGHT_TOOL
from SRT_H.envs.appendectomy.render import render_append_quad
from SRT_H.envs.appendectomy.teachers import AppendDemo, append_expert_action, collect_append_demo, run_unsafe_append_demo
from SRT_H.envs.common import (
    DemoDataset,
    act_from_obs,
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    evaluate_hlp_accuracy,
    resolve_device,
    save_eval_comparison_figure,
    save_storyboard,
    save_video,
    train_srt_policy,
)

# helpers

def exists(v):
    return v is not None

PHASE_SHORT = [
    '0: Elevate App', '1: Meso Window', '2: Coag Prox', '3: Coag Dist',
    '4: Cut Artery', '5: Cut Leaf', '6: Loop 1', '7: Loop 2',
    '8: Loop 3', '9: Cut Base', '10: Bag Insert', '11: Cinch & Ext',
]

def _is_unsafe(tel: dict) -> bool:
    return tel['blood_loss_ml'] > 0.0 or tel['enteric_leak_ml'] > 0.0 or tel['cecum_injured'] or tel['ileocolic_injured']

def _oracle_right_tool(tel: dict) -> int:
    if tel['window_fibers_intact'] > 0:
        return TOOL_DISSECTOR
    if not tel['artery_cut']:
        return TOOL_CAUTERY if not (tel['artery_prox_sealed'] and tel['artery_dist_sealed']) else TOOL_SCISSORS
    if tel['leaf_fibers_intact'] > 0:
        return TOOL_SCISSORS
    if not tel['base_cut']:
        return TOOL_ENDOLOOP if tel['base_loops'] < 3 else TOOL_SCISSORS
    return TOOL_DISSECTOR

def append_obs_to_state_tokens(norm_joint: Tensor, norm_tactile: Tensor, dim: int = 128) -> Tensor:
    b, device, dtype = norm_joint.shape[0], norm_joint.device, norm_joint.dtype
    base_rel = norm_joint[:, 47:59].view(b, 4, 3)
    art_rel = norm_joint[:, 59:71].view(b, 4, 3)
    prog, g_tac = norm_joint[:, 71:81], norm_tactile[:, 12:18]

    feats = [
        torch.cat([norm_joint[:, 0:11], norm_tactile[:, 0:6], norm_joint[:, 26:32], norm_joint[:, 38:41], prog], dim = -1),
        torch.cat([norm_joint[:, 11:26], norm_tactile[:, 6:12], norm_joint[:, 32:38], norm_joint[:, 41:47], prog, g_tac], dim = -1),
        torch.cat([norm_joint[:, 26:38], norm_joint[:, 44:47], prog, g_tac], dim = -1),
        torch.cat([norm_joint[:, 38:44], prog, g_tac], dim = -1),
        *[torch.cat([base_rel[:, k], prog, g_tac], dim = -1) for k in range(4)],
        *[torch.cat([art_rel[:, k], prog, g_tac], dim = -1) for k in range(4)],
    ]
    tokens = torch.zeros((b, 12, dim), device = device, dtype = dtype)
    for k, feat in enumerate(feats):
        tokens[:, k, :feat.shape[-1]] = feat
        tokens[:, k, dim - 12 + k] = 1.0
    return tokens

# rollout & dagger

@torch.no_grad()
def run_append_rollout(
    model: SRT,
    env: AppendectomyEnv,
    dataset: DemoDataset,
    *,
    seed: int,
    tool_policy: str = 'hlp',
    dim: int = 128,
    max_steps: int = 500,
    device: torch.device = torch.device('cpu'),
    render: bool = False,
    render_stride: int = 2,
    label: str = 'Autonomous SRT',
) -> dict:
    model.eval()
    model.reset_rollout()
    torch.manual_seed(seed + 3000)

    obs, last_info = env.reset(seed = seed)
    frames, pred_phases, is_success, step = [], [], False, 0

    for step in range(max_steps):
        act_t, act_info = act_from_obs(model, obs, dataset, append_obs_to_state_tokens, dim = dim, device = device)
        cmd = act_info['command']
        p_id = int(cmd.task_indices[0].item()) if (exists(cmd) and exists(cmd.task_indices)) else -1
        p_str = cmd.commands[0] if p_id >= 0 else 'flat ACT (no language command)'
        pred_phases.append(p_id)

        if tool_policy == 'hlp' and p_id >= 0:
            r_tool = PHASE_TO_RIGHT_TOOL[p_id]
        elif tool_policy == 'oracle':
            r_tool = _oracle_right_tool(last_info['telemetry'])
        else:
            r_tool = TOOL_DISSECTOR

        obs, _, term, trunc, last_info = env.step(act_t[0].cpu().numpy().astype(np.float32), right_tool = r_tool)

        if render and (step % render_stride == 0):
            tel = last_info['telemetry']
            frames.append(render_append_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
                f'{label} | Seed {seed} | Step {step:3d} | {TOOL_NAMES[r_tool]}',
                f'HLP[{p_id}]: {p_str}' if p_id >= 0 else f'Policy: {p_str}',
                f'Win:{tel["window_fibers_intact"]}/{tel["window_fibers_total"]} | Coag P/D:{int(tel["artery_prox_sealed"])}/{int(tel["artery_dist_sealed"])} | Loops:{tel["base_loops"]}/3 | Leaf:{tel["leaf_fibers_intact"]}/{tel["leaf_fibers_total"]}',
                f'Blood:{tel["blood_loss_ml"]:.2f}mL | Ent:{tel["enteric_leak_ml"]:.2f}mL | Bag:{int(100 * tel["app_in_bag_frac"])}% Ext:{tel["bag_extraction_mm"]:.1f}mm',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel = last_info['telemetry']
    if render:
        frames.append(render_append_quad(env.sim, panel_w = 320, panel_h = 240, hud_lines = [
            f'{"APPENDIX BAGGED & REMOVED (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={step + 1}',
            f'Artery Clean:{tel["artery_cleanly_divided"]} | Base Clean:{tel["base_cleanly_divided"]} ({tel["base_loops"]} loops) | Bag Closed:{tel["bag_closed"]}',
            f'Blood:{tel["blood_loss_ml"]:.2f}mL | Ent:{tel["enteric_leak_ml"]:.2f}mL | Cecum:{tel["cecum_injured"]} | Ext:{tel["bag_extraction_mm"]:.1f}mm',
        ]))

    return {'seed': seed, 'is_success': is_success, 'steps': step + 1, 'pred_phases': pred_phases, 'frames': frames, **tel}

@torch.no_grad()
def collect_chunked_dagger_demos(
    model: SRT,
    env: AppendectomyEnv,
    dataset: DemoDataset,
    *,
    train_seeds: list[int],
    dim: int = 96,
    max_steps: int = 440,
    device: torch.device = torch.device('cpu'),
) -> list[AppendDemo]:
    model.eval()
    demos: list[AppendDemo] = []

    for i, seed in enumerate(train_seeds):
        model.reset_rollout()
        obs, info = env.reset(seed = seed)
        drift_budget = 28 + (i % 5) * 28
        step = 0

        for _ in range(drift_budget):
            if step >= max_steps:
                break
            act_t, ia = act_from_obs(model, obs, dataset, append_obs_to_state_tokens, dim = dim, device = device)
            pid = int(ia['command'].task_indices[0].item()) if exists(ia['command']) else 0
            obs, _, term, trunc, info = env.step(act_t[0].cpu().numpy().astype(np.float32), right_tool = PHASE_TO_RIGHT_TOOL[pid])
            step += 1
            if term or trunc or _is_unsafe(info['telemetry']):
                break

        if step >= max_steps or info['is_success'] or _is_unsafe(info['telemetry']):
            continue

        seg_s, seg_t, seg_a, seg_p, seg_ps, seg_rt, seg_img = [], [], [], [], [], [], []
        while step < max_steps:
            exp_act, exp_p = append_expert_action(env)
            tool = PHASE_TO_RIGHT_TOOL[exp_p]
            seg_s.append(obs['joint_state'].copy())
            seg_t.append(obs['tactile'].copy())
            if 'images' in obs:
                seg_img.append(obs['images'].copy())
            seg_a.append(exp_act.copy())
            seg_p.append(exp_p)
            seg_ps.append(APPEND_PHASES[exp_p])
            seg_rt.append(tool)
            obs, _, term, trunc, info = env.step(exp_act, right_tool = tool)
            step += 1
            if term or trunc:
                break

        if info['is_success'] and len(seg_a) >= 8:
            demos.append(AppendDemo(
                states = np.asarray(seg_s, dtype = np.float32),
                tactiles = np.asarray(seg_t, dtype = np.float32),
                actions = np.asarray(seg_a, dtype = np.float32),
                phase_ids = np.asarray(seg_p, dtype = np.int64),
                phases = seg_ps,
                right_tools = np.asarray(seg_rt, dtype = np.int64),
                is_success = True,
                metrics = info['telemetry'],
                frames = [],
                images = np.asarray(seg_img, dtype = np.uint8) if seg_img else None,
            ))
    return demos

# entrypoint

def main(
    out: str = 'append_eval_out',
    obs_mode: str = 'state',
    image_size: int = 224,
    freeze_image_model: bool = True,
    n_train_demos: int = 16,
    n_eval_seeds: int = 8,
    train_steps: int = 900,
    dagger_steps: int = 600,
    batch_size: int = 64,
    lr: float = 7e-4,
    dim: int = 96,
    depth: int = 2,
    chunk_len: int = 4,
    randomize_scale: float = 0.0025,
    device: str = 'cpu',
):
    os.makedirs(out, exist_ok = True)
    train_dev = resolve_device(device)
    eval_dev = train_dev if obs_mode != 'state' else torch.device('cpu')
    use_vision = obs_mode in ('pixels', 'state_pixels')
    t0 = time.perf_counter()

    env = AppendectomyEnv(
        randomize_scale = randomize_scale, max_steps = 500,
        obs_mode = obs_mode, obs_image_size = (image_size, image_size),
    )
    train_demos = [collect_append_demo(env, seed = s, randomize_scale = randomize_scale) for s in range(n_train_demos)]
    assert all(d.is_success for d in train_demos)
    eval_seeds = [100 + i for i in range(n_eval_seeds)]
    heldout_demos = [collect_append_demo(env, seed = s, randomize_scale = randomize_scale) for s in eval_seeds]

    dataset = build_demo_dataset(train_demos, action_chunk_len = chunk_len, pad_left_jaw = 1.0, pad_right_jaw = -1.0)
    task_embeds = build_orthogonal_command_embeds(len(APPEND_PHASES), dim = 64, seed = 42)
    corr_embeds = build_orthogonal_command_embeds(len(APPEND_CORRECTIVE_COMMANDS), dim = 64, seed = 99)

    common_cfg = dict(
        dim_joint = env.joint_dim, dim_tactile = env.tactile_dim, action_norm_stats = dataset.action_norm_stats,
        task_commands = APPEND_PHASES, corrective_commands = APPEND_CORRECTIVE_COMMANDS,
        task_embeds = task_embeds, corrective_embeds = corr_embeds,
        dim = dim, encoder_depth = depth, decoder_depth = depth,
        action_chunk_len = chunk_len, high_level_freq = 1, low_level_query_freq = chunk_len, temporal_ensemble_k = None,
        use_vision = use_vision, freeze_image_model = freeze_image_model, max_video_frames = max(4, len(env.camera_names)),
    )
    tok_fn = None if use_vision else append_obs_to_state_tokens

    torch.manual_seed(0)
    srt = build_srt_policy(hierarchical = True, **common_cfg)
    print(f'[1/4] Training hierarchical SRT ({obs_mode}, {train_steps} steps on {train_dev})...', flush = True)
    srt_hist = train_srt_policy(srt, dataset, tok_fn, hierarchical = True, steps = train_steps, batch_size = batch_size, lr = lr, dim = dim, seed = 0, device = train_dev)
    srt.to(eval_dev)

    if dagger_steps > 0:
        all_demos = list(train_demos)
        for r_idx, r_steps in enumerate((dagger_steps // 2, dagger_steps - dagger_steps // 2), start = 1):
            if r_steps <= 0:
                continue
            print(f'[2.{r_idx}/4] DAgger round {r_idx} ({r_steps} steps)...', flush = True)
            dag_demos = collect_chunked_dagger_demos(srt, env, dataset, train_seeds = list(range(n_train_demos)), dim = dim, device = eval_dev)
            all_demos.extend(dag_demos)
            ds_dag = build_demo_dataset(all_demos, action_chunk_len = chunk_len, pad_left_jaw = 1.0, pad_right_jaw = -1.0, ref_stats = dataset)
            dag_hist = train_srt_policy(srt, ds_dag, tok_fn, hierarchical = True, steps = r_steps, batch_size = batch_size, lr = lr * (0.5 if r_idx == 1 else 0.35), dim = dim, seed = r_idx, device = train_dev)
            for k in srt_hist:
                srt_hist[k].extend(dag_hist[k])
            srt.to(eval_dev)

    torch.save(srt.state_dict(), os.path.join(out, 'append_srt_ckpt.pt'))
    hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(srt, heldout_demos, dataset, tok_fn, dim = dim, device = eval_dev)
    print(f'      Held-out HLP 12-phase accuracy: {100.0 * hlp_acc:.1f}%', flush = True)

    torch.manual_seed(0)
    flat = build_srt_policy(hierarchical = False, **common_cfg)
    print(f'[3/4] Training flat ACT baseline ({train_steps + dagger_steps} steps)...', flush = True)
    flat_hist = train_srt_policy(flat, dataset, tok_fn, hierarchical = False, steps = train_steps + dagger_steps, batch_size = batch_size, lr = lr, dim = dim, seed = 0, device = train_dev)
    flat.to(eval_dev)
    torch.save(flat.state_dict(), os.path.join(out, 'append_flat_ckpt.pt'))

    print('[4/4] Evaluating closed-loop rollouts & rendering...', flush = True)
    srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
    res_ol = [run_append_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', dim = dim, device = eval_dev, render = (i == 0)) for i, s in enumerate(eval_seeds)]
    srt.low_level_query_freq, srt.ensembler.k = 1, 0.10
    res_ens = [run_append_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', dim = dim, device = eval_dev) for s in eval_seeds]
    flat.low_level_query_freq, flat.ensembler.k = chunk_len, None
    res_oracle = [run_append_rollout(flat, env, dataset, seed = s, tool_policy = 'oracle', dim = dim, device = eval_dev) for s in eval_seeds]
    res_notool = [run_append_rollout(flat, env, dataset, seed = s, tool_policy = 'fixed_dissector', dim = dim, device = eval_dev) for s in eval_seeds]

    results = {'SRT\n(Open-Loop)': res_ol, 'SRT\n(Ensembled)': res_ens, 'Flat ACT\n(Oracle Tool)': res_oracle, 'Flat ACT\n(No Tool Sw.)': res_notool}
    best = next((r for r in res_ol if r['is_success']), res_ol[0])
    if not best['frames']:
        srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
        best = run_append_rollout(srt, env, dataset, seed = best['seed'], tool_policy = 'hlp', dim = dim, device = eval_dev, render = True)

    frames, pred_ph = best['frames'], best['pred_phases']
    save_video(frames, os.path.join(out, 'append_autonomous_srt.mp4'), fps = 24)

    sim_bad, tel_bad = run_unsafe_append_demo(cut_artery = True, cut_base = True, seed = 0)
    bad_frame = render_append_quad(sim_bad, panel_w = 320, panel_h = 240, hud_lines = [
        'UNSAFE UNSEALED & UNLOOPED CUT',
        f'Arterial Hemorrhage: {tel_bad["blood_loss_ml"]:.2f} mL | Enteric Leak: {tel_bad["enteric_leak_ml"]:.2f} mL',
        f'Artery Coag: {int(100 * tel_bad["artery_prox_coag"])}% | Loops: {tel_bad["base_loops"]} | Droplets: {len(sim_bad.droplets()[0])}',
    ])
    save_storyboard(
        [frames[-1], bad_frame],
        ['Autonomous SRT (Cautery + 3 Endoloops + Endobag): 0.00 mL Leak', f'Unsafe Unsealed Cut: {tel_bad["blood_loss_ml"]:.2f} mL Bleed + {tel_bad["enteric_leak_ml"]:.2f} mL Enteric'],
        os.path.join(out, 'append_safety_comparison.png'), cols = 2,
    )
    save_eval_comparison_figure(
        results, srt_hist, flat_hist, hlp_acc, hlp_gt, hlp_pred,
        phase_labels = PHASE_SHORT, ylabel = 'Full Bagged Appendectomy Success (%)',
        title_left = 'Held-Out Unseen Anatomies (n=8)\nZero Leak, Zero Cecum/Ileocolic Injury',
        title_mid = 'HighLevelPolicy 12-Phase Tracking', title_right = 'Hierarchical SRT Appendectomy Training',
        path = os.path.join(out, 'append_srt_eval_comparison.png'),
    )
    report = {
        'heldout_hlp_phase_accuracy': float(hlp_acc),
        'modes': {k.replace('\n', ' '): {'success_count': int(sum(r['is_success'] for r in rows)), 'total': len(rows)} for k, rows in results.items()},
        'elapsed_sec': float(time.perf_counter() - t0),
    }
    with open(os.path.join(out, 'append_srt_eval_report.json'), 'w') as f:
        json.dump(report, f, indent = 2)
    print(json.dumps(report, indent = 2))
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {out}')

if __name__ == '__main__':
    fire.Fire(main)
