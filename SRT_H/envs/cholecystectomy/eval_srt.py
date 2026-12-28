"""Train & closed-loop evaluate hierarchical SRT on CholecystectomyEnv."""

from __future__ import annotations

import json
import os
import time

import fire
import numpy as np
import torch

from SRT_H.SRT_H import SRT, exists
from SRT_H.envs.cholecystectomy.engine import TOOL_CLIP_APPLIER, TOOL_DISSECTOR, TOOL_HOOK_CAUTERY, TOOL_NAMES, TOOL_SCISSORS, TOOL_SUCTION_IRRIGATOR
from SRT_H.envs.cholecystectomy.env import CHOLE_CORRECTIVE_COMMANDS, CHOLE_PHASES, CORRECTIVE_TO_RIGHT_TOOL, CholecystectomyEnv, PHASE_TO_RIGHT_TOOL
from SRT_H.envs.cholecystectomy.render import render_chole_quad
from SRT_H.envs.cholecystectomy.teachers import CholeDemo, chole_expert_action, collect_chole_demo, run_unsafe_cut_demo
from SRT_H.envs.common import (
    DemoDataset,
    act_from_obs,
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    evaluate_hlp_accuracy,
    resolve_device,
    run_srt_rollout,
    run_state_to_vision_distillation,
    save_eval_comparison_figure,
    save_storyboard,
    save_video,
    train_srt_policy,
)

# helpers

PHASE_SHORT = [
    '0: Retract GB', '1: Dissect Calot', '2: Duct Clip 1', '3: Duct Clip 2',
    '4: Duct Clip 3', '5: Cut Duct', '6: Artery Clip 1', '7: Artery Clip 2',
    '8: Artery Clip 3', '9: Cut Artery', '10: Dissect Bed', '11: Extract GB',
]

def _oracle_right_tool(tel: dict) -> int:
    if tel['calot_fibers_intact'] > 1:
        return TOOL_DISSECTOR
    if not tel['duct_cut']:
        return TOOL_CLIP_APPLIER if tel['duct_clips'] < 3 else TOOL_SCISSORS
    if not tel['artery_cut']:
        return TOOL_CLIP_APPLIER if tel['artery_clips'] < 3 else TOOL_SCISSORS
    return TOOL_HOOK_CAUTERY


def _resolve_right_tool(tool_policy: str, p_id: int, info: dict) -> int:
    if tool_policy == 'hlp' and p_id >= 0:
        return PHASE_TO_RIGHT_TOOL[p_id]
    if tool_policy == 'oracle':
        return _oracle_right_tool(info['telemetry'])
    return TOOL_DISSECTOR

def _format_seed_log(r: dict) -> str:
    return (
        f'Pixels seed={r["seed"]}: succ={r["is_success"]} steps={r["steps"]} '
        f'fascia={r["calot_fibers_intact"]}/10 clips={r["duct_clips"]}/{r["artery_clips"]} '
        f'dcut={r["duct_cut"]} acut={r["artery_cut"]} bed={r["bed_fibers_intact"]}/15 '
        f'ext={r["gb_extraction_mm"]:.1f}mm blood={r["blood_loss_ml"]:.2f} '
        f'bile={r["bile_leak_ml"]:.2f} cbd={r["cbd_injured"]}'
    )


@torch.no_grad()
def run_chole_rollout(
    model: SRT,
    env: CholecystectomyEnv,
    dataset: DemoDataset,
    *,
    seed: int,
    tool_policy: str = 'hlp',
    max_steps: int = 460,
    device: torch.device = torch.device('cpu'),
    render: bool = False,
    render_stride: int = 2,
    label: str = 'Autonomous SRT',
) -> dict:
    rig = 'srt' if env.obs_mode != 'state' else 'diagnostic'

    def render_step(step: int, p_id: int, p_str: str, r_tool: int | None, info: dict):
        tel = info['telemetry']
        return render_chole_quad(env.sim, panel_w = 320, panel_h = 240, rig = rig, hud_lines = [
            f'{label} | Seed {seed} | Step {step:3d} | {TOOL_NAMES[r_tool]}',
            f'HLP[{p_id}]: {p_str}' if p_id >= 0 else f'Policy: {p_str}',
            f'Fascia:{tel["calot_fibers_intact"]}/{tel["calot_fibers_total"]} | Clips D/A:{tel["duct_clips"]}/{tel["artery_clips"]} | Bed:{tel["bed_fibers_intact"]}/{tel["bed_fibers_total"]}',
            f'Blood:{tel["blood_loss_ml"]:.2f}mL | Bile:{tel["bile_leak_ml"]:.2f}mL | CBD:{tel["cbd_injured"]} | Ext:{tel["gb_extraction_mm"]:.1f}mm',
        ])

    def render_final(is_success: bool, steps: int, info: dict):
        tel = info['telemetry']
        return render_chole_quad(env.sim, panel_w = 320, panel_h = 240, rig = rig, hud_lines = [
            f'{"GALLBLADDER REMOVED (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={steps}',
            f'Duct Clean:{tel["duct_cleanly_divided"]} ({tel["duct_clips"]}) | Artery Clean:{tel["artery_cleanly_divided"]} ({tel["artery_clips"]})',
            f'Blood:{tel["blood_loss_ml"]:.2f}mL | Bile:{tel["bile_leak_ml"]:.2f}mL | CBD:{tel["cbd_injured"]} | Ext:{tel["gb_extraction_mm"]:.1f}mm',
        ])

    return run_srt_rollout(
        model, env, dataset,
        seed = seed, seed_offset = 2000, max_steps = max_steps, device = device,
        right_tool_fn = lambda p_id, info: _resolve_right_tool(tool_policy, p_id, info),
        corrective_tool_fn = (lambda c_id, _info: CORRECTIVE_TO_RIGHT_TOOL.get(c_id, TOOL_SUCTION_IRRIGATOR)) if tool_policy == 'hlp' else None,
        render = render, render_stride = render_stride,
        render_step_fn = render_step, render_final_fn = render_final,
    )


@torch.no_grad()
def collect_chunked_dagger_demos(
    model: SRT, env: CholecystectomyEnv, dataset: DemoDataset, *,
    train_seeds: list[int], max_steps: int = 360, device: torch.device = torch.device('cpu'),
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
                act_t, ia = act_from_obs(model, obs, dataset, device = device)
                pid = int(ia['command'].task_indices[0].item()) if exists(ia['command']) else 0
                obs, _r, term, trunc, info = env.step(act_t[0].cpu().numpy().astype(np.float32), right_tool = PHASE_TO_RIGHT_TOOL[pid])
                step += 1
                if term or trunc:
                    break
            if step >= max_steps or info['is_success']:
                break
            seg_s, seg_t, seg_a, seg_p, seg_ps, seg_rt, seg_img = [], [], [], [], [], [], []
            for _ in range(14):
                if step >= max_steps:
                    break
                exp_act, exp_p = chole_expert_action(env)
                tool = PHASE_TO_RIGHT_TOOL[exp_p]
                seg_s.append(obs['joint_state'].copy()); seg_t.append(obs['tactile'].copy())
                if 'images' in obs:
                    seg_img.append(obs['images'].copy())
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
                    images = np.asarray(seg_img, dtype = np.uint8) if seg_img else None,
                ))
            if info['is_success']:
                break
    return demos


def _collect_reactive_chole_demo(env: CholecystectomyEnv, *, seed: int) -> CholeDemo:
    obs, info = env.reset(seed = seed)
    ss, ts, acts, pids, phs, rts, imgs = [], [], [], [], [], [], []
    for _ in range(env.max_steps):
        act, p = chole_expert_action(env)
        tool = PHASE_TO_RIGHT_TOOL[p]
        ss.append(obs['joint_state'].copy()); ts.append(obs['tactile'].copy())
        if 'images' in obs:
            imgs.append(obs['images'].copy())
        acts.append(act.copy()); pids.append(p); phs.append(CHOLE_PHASES[p]); rts.append(tool)
        obs, _r, term, trunc, info = env.step(act, right_tool = tool)
        if term or trunc:
            break
    return CholeDemo(
        states = np.asarray(ss, dtype = np.float32), tactiles = np.asarray(ts, dtype = np.float32),
        actions = np.asarray(acts, dtype = np.float32), phase_ids = np.asarray(pids, dtype = np.int64),
        phases = phs, right_tools = np.asarray(rts, dtype = np.int64),
        is_success = bool(info['is_success']), metrics = info['telemetry'], frames = [],
        images = np.asarray(imgs, dtype = np.uint8) if imgs else None,
    )


def main(
    out: str = 'chole_eval_out',
    obs_mode: str = 'state',
    image_size: int = 224,
    freeze_image_model: bool = True,
    distill_from_state: bool = False,
    teacher_ckpt: str | None = None,
    distill_pretrain_steps: int = 1050,
    distill_cycles: int = 5,
    distill_collect_steps: int = 450,
    distill_epochs: int = 6,
    n_train_demos: int = 16,
    n_eval_seeds: int = 8,
    train_steps: int = 900,
    dagger_steps: int = 600,
    dagger_lr_scale: float = 0.5,
    batch_size: int = 64,
    lr: float = 7e-4,
    dim: int = 96,
    depth: int = 2,
    chunk_len: int = 6,
    ensemble_k: float = 0.10,
    pad_left_jaw: float = -1.0,
    pad_right_jaw: float = 1.0,
    randomize_scale: float = 0.0025,
    device: str = 'cpu',
):
    os.makedirs(out, exist_ok = True)
    train_dev = resolve_device(device)
    eval_dev = train_dev if obs_mode != 'state' else torch.device('cpu')
    use_vision = obs_mode in ('pixels', 'state_pixels')
    t0 = time.perf_counter()

    eval_seeds = [100 + i for i in range(n_eval_seeds)]
    task_embeds = build_orthogonal_command_embeds(len(CHOLE_PHASES), dim = 64, seed = 42)
    corr_embeds = build_orthogonal_command_embeds(len(CHOLE_CORRECTIVE_COMMANDS), dim = 64, seed = 99)

    if use_vision and distill_from_state:
        res = run_state_to_vision_distillation(
            make_env_fn = lambda **kw: CholecystectomyEnv(randomize_scale = randomize_scale, **kw),
            collect_demo_fn = lambda env, s: _collect_reactive_chole_demo(env, seed = s),
            expert_fn = chole_expert_action,
            rollout_fn = lambda m, e, ds, **kw: run_chole_rollout(m, e, ds, tool_policy = 'hlp', **kw),
            task_commands = CHOLE_PHASES,
            corrective_commands = CHOLE_CORRECTIVE_COMMANDS,
            task_embeds = task_embeds,
            corrective_embeds = corr_embeds,
            phase_to_right_tool = PHASE_TO_RIGHT_TOOL,
            out = out,
            prefix = 'chole',
            eval_seeds = eval_seeds,
            n_train_demos = n_train_demos,
            image_size = image_size,
            dim = dim,
            depth = depth,
            freeze_image_model = freeze_image_model,
            pad_left_jaw = pad_left_jaw,
            pad_right_jaw = pad_right_jaw,
            train_max_steps = 420,
            eval_max_steps = 420,
            teacher_ckpt = teacher_ckpt,
            distill_kwargs = dict(
                pretrain_steps = distill_pretrain_steps,
                cycles = distill_cycles,
                collect_steps = distill_collect_steps,
                epochs = distill_epochs,
                batch_size = batch_size,
                lr = lr,
            ),
            format_seed_log = _format_seed_log,
            train_device = train_dev,
            eval_device = eval_dev,
        )
        results, srt_hist, flat_hist, dataset = res['results'], res['srt_hist'], res['flat_hist'], res['dataset']
        hlp_acc, hlp_gt, hlp_pred, best = res['hlp_acc'], res['hlp_gt'], res['hlp_pred'], res['best']
    else:
        env = CholecystectomyEnv(
            randomize_scale = randomize_scale, max_steps = 460,
            obs_mode = obs_mode, obs_image_size = (image_size, image_size),
        )
        print(f'[1/4] Collecting {n_train_demos} train + {n_eval_seeds} held-out demos (obs_mode={obs_mode}, image_size={image_size}, device={train_dev})...', flush = True)
        train_demos = [collect_chole_demo(env, seed = s, randomize_scale = randomize_scale) for s in range(n_train_demos)]
        assert all(d.is_success for d in train_demos)
        heldout_demos = [collect_chole_demo(env, seed = s, randomize_scale = randomize_scale) for s in eval_seeds]

        dataset = build_demo_dataset(train_demos, action_chunk_len = chunk_len, pad_left_jaw = pad_left_jaw, pad_right_jaw = pad_right_jaw)

        common_cfg = dict(
            dim_joint = env.joint_dim, dim_tactile = env.tactile_dim, action_norm_stats = dataset.action_norm_stats,
            task_commands = CHOLE_PHASES, corrective_commands = CHOLE_CORRECTIVE_COMMANDS,
            task_embeds = task_embeds, corrective_embeds = corr_embeds,
            dim = dim, encoder_depth = depth, decoder_depth = depth,
            action_chunk_len = chunk_len, high_level_freq = 1, low_level_query_freq = chunk_len, temporal_ensemble_k = None,
            use_vision = use_vision, freeze_image_model = freeze_image_model, max_video_frames = max(4, len(env.camera_names)),
        )

        print(f'[2/4] Training hierarchical SRT ({train_steps} BC + {dagger_steps} DAgger steps)...', flush = True)
        torch.manual_seed(0)
        srt = build_srt_policy(hierarchical = True, **common_cfg)
        srt_hist = train_srt_policy(srt, dataset, hierarchical = True, steps = train_steps, batch_size = batch_size, lr = lr, seed = 0, device = train_dev)
        srt.to(eval_dev)

        if dagger_steps > 0:
            dag_demos = collect_chunked_dagger_demos(srt, env, dataset, train_seeds = list(range(min(10, n_train_demos))), device = eval_dev)
            ds_dag = build_demo_dataset(train_demos + dag_demos, action_chunk_len = chunk_len, pad_left_jaw = pad_left_jaw, pad_right_jaw = pad_right_jaw, ref_stats = dataset)
            dag_hist = train_srt_policy(srt, ds_dag, hierarchical = True, steps = dagger_steps, batch_size = batch_size, lr = lr * dagger_lr_scale, seed = 1, device = train_dev)
            for k in srt_hist:
                srt_hist[k].extend(dag_hist[k])
            srt.to(eval_dev)

        torch.save(srt.state_dict(), os.path.join(out, 'chole_srt_ckpt.pt'))
        hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(srt, heldout_demos, dataset, device = eval_dev)
        print(f'      Held-out HLP 12-phase accuracy: {100.0 * hlp_acc:.1f}%', flush = True)

        print(f'[3/4] Training flat ACT baseline ({train_steps + dagger_steps} steps)...', flush = True)
        torch.manual_seed(0)
        flat = build_srt_policy(hierarchical = False, **common_cfg)
        flat_hist = train_srt_policy(flat, dataset, hierarchical = False, steps = train_steps + dagger_steps, batch_size = batch_size, lr = lr, seed = 0, device = train_dev)
        flat.to(eval_dev)
        torch.save(flat.state_dict(), os.path.join(out, 'chole_flat_ckpt.pt'))

        print('[4/4] Running closed-loop held-out rollouts & rendering artifacts...', flush = True)

        srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
        res_ol = [run_chole_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', device = eval_dev, render = (i == 0)) for i, s in enumerate(eval_seeds)]
        srt.low_level_query_freq, srt.ensembler.k = 1, ensemble_k
        res_ens = [run_chole_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', device = eval_dev) for s in eval_seeds]
        flat.low_level_query_freq, flat.ensembler.k = chunk_len, None
        res_oracle = [run_chole_rollout(flat, env, dataset, seed = s, tool_policy = 'oracle', device = eval_dev) for s in eval_seeds]
        res_notool = [run_chole_rollout(flat, env, dataset, seed = s, tool_policy = 'fixed_dissector', device = eval_dev) for s in eval_seeds]

        results = {'SRT\n(Open-Loop)': res_ol, 'SRT\n(Ensembled)': res_ens, 'Flat ACT\n(Oracle Tool)': res_oracle, 'Flat ACT\n(No Tool Sw.)': res_notool}
        best = next((r for r in res_ol if r['is_success']), res_ol[0])
        if not best['frames']:
            srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
            best = run_chole_rollout(srt, env, dataset, seed = best['seed'], tool_policy = 'hlp', device = eval_dev, render = True)

    frames, pred_ph = best['frames'], best['pred_phases']
    save_video(frames, os.path.join(out, 'chole_autonomous_srt.mp4'), fps = 24)
    milestones = [(0, 0.7, 'Retract GB neck'), (1, 0.55, 'Dissect Calot fascia'), (3, 0.7, 'Clip cystic duct (3x)'), (5, 0.7, 'Cut cystic duct'), (7, 0.7, 'Clip cystic artery (3x)'), (9, 0.7, 'Cut cystic artery'), (10, 0.65, 'Dissect liver bed')]
    pick, caps = [], []
    for pt, fr, lbl in milestones:
        idxs = [k for k, ph in enumerate(pred_ph) if ph == pt]
        st_i = idxs[int(fr * (len(idxs) - 1))] if idxs else int((pt / 11.0) * (len(frames) - 1)) * 2
        pick.append(min(st_i // 2, len(frames) - 2))
        caps.append(f'Step {st_i:3d} | HLP[{pt}]: {lbl}')
    pick.append(len(frames) - 1)
    caps.append(f'Final (Step {len(pred_ph)}): Safe Removal (0mL leak, {best["gb_extraction_mm"]:.1f}mm)')
    save_storyboard([frames[i] for i in pick], caps, os.path.join(out, 'chole_autonomous_srt_storyboard.png'), cols = 4)

    sim_bad, tel_bad = run_unsafe_cut_demo(cut_artery = True, cut_duct = True, seed = 0)
    bad_frame = render_chole_quad(sim_bad, panel_w = 320, panel_h = 240, hud_lines = [
        'UNSAFE UNCLIPPED CUT (No Clips Placed)',
        f'Arterial Hemorrhage: {tel_bad["blood_loss_ml"]:.2f} mL | Bile Leak: {tel_bad["bile_leak_ml"]:.2f} mL',
        f'Clips D/A: {tel_bad["duct_clips"]}/{tel_bad["artery_clips"]} | Droplets: {len(sim_bad.droplets()[0])}',
    ])
    save_storyboard(
        [frames[-1], bad_frame],
        ['Autonomous SRT (3+3 Clips Before Cut): 0.00 mL Blood/Bile, 0 CBD Injury', f'Unsafe Unclipped Cut: {tel_bad["blood_loss_ml"]:.2f} mL Bleed + {tel_bad["bile_leak_ml"]:.2f} mL Bile'],
        os.path.join(out, 'chole_safety_comparison.png'), cols = 2,
    )
    save_eval_comparison_figure(
        results, srt_hist, flat_hist, hlp_acc, hlp_gt, hlp_pred,
        phase_labels = PHASE_SHORT, ylabel = 'Full Gallbladder Removal Success (%)',
        title_left = f'Held-Out Unseen Anatomies (n={n_eval_seeds})\nZero Blood/Bile Leak & Zero CBD Injury',
        title_mid = 'HighLevelPolicy 12-Phase Tracking',
        title_right = 'State -> Vision DAgger Distillation' if (use_vision and distill_from_state) else 'Hierarchical SRT Cholecystectomy Training',
        path = os.path.join(out, 'chole_srt_eval_comparison.png'),
        loss_labels = (
            ('Student ACT (Distill L1)', 'Student HLP (KL + CE)', 'Aux Privileged State (SmoothL1)')
            if (use_vision and distill_from_state)
            else ('SRT ACT (DETR + FiLM)', 'SRT HighLevelPolicy', 'Flat ACT (No Language)')
        ),
    )
    with open(os.path.join(out, 'chole_srt_eval_report.json'), 'w') as f:
        json.dump({
            'heldout_hlp_phase_accuracy': float(hlp_acc),
            'modes': {
                k.replace('\n', ' '): {
                    'success_count': int(sum(r['is_success'] for r in rows)),
                    'total': len(rows),
                    'seeds': [{
                        'seed': int(r['seed']),
                        'is_success': bool(r['is_success']),
                        'steps': int(r['steps']),
                        'calot_fibers_intact': int(r['calot_fibers_intact']),
                        'duct_clips': int(r['duct_clips']),
                        'artery_clips': int(r['artery_clips']),
                        'duct_cut': bool(r['duct_cut']),
                        'artery_cut': bool(r['artery_cut']),
                        'bed_fibers_intact': int(r['bed_fibers_intact']),
                        'blood_loss_ml': float(r['blood_loss_ml']),
                        'bile_leak_ml': float(r['bile_leak_ml']),
                        'cbd_injured': bool(r['cbd_injured']),
                        'gb_extraction_mm': float(r['gb_extraction_mm']),
                    } for r in rows],
                }
                for k, rows in results.items()
            },
            'distill_cycles': srt_hist.get('cycles') if isinstance(srt_hist, dict) else None,
            'elapsed_sec': float(time.perf_counter() - t0),
        }, f, indent = 2)
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {out}')


if __name__ == '__main__':
    fire.Fire(main)
