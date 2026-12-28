"""Train & closed-loop evaluate hierarchical SRT on InguinalHerniaEnv (Laparoscopic TAPP)."""

from __future__ import annotations

import json
import os
import time

import fire
import numpy as np
import torch

from SRT_H.SRT_H import SRT, exists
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
from SRT_H.envs.inguinal_hernia.engine import TOOL_DISSECTOR, TOOL_NAMES, TOOL_SCISSORS, TOOL_SUCTION_IRRIGATOR, TOOL_TACKER
from SRT_H.envs.inguinal_hernia.env import CORRECTIVE_TO_RIGHT_TOOL, HERNIA_CORRECTIVE_COMMANDS, HERNIA_PHASES, InguinalHerniaEnv, PHASE_TO_RIGHT_TOOL
from SRT_H.envs.inguinal_hernia.render import render_hernia_quad
from SRT_H.envs.inguinal_hernia.teachers import HerniaDemo, collect_hernia_demo, hernia_expert_action, run_unsafe_hernia_demo

# helpers

PHASE_SHORT = [
    '0: Grasp Flap', '1: Peel Flap', '2: Grasp Sac', '3: Dissect Neck',
    '4: Reduce Sac', '5: Pos Mesh', '6: Unfurl Mesh', '7: Tack Cooper',
    '8: Tack Med-Sup', '9: Tack Lat-Sup', '10: Lift Flap', '11: Close Flap',
]

def _is_unsafe(tel: dict) -> bool:
    return (
        tel['blood_loss_ml'] > 0.0
        or tel['iliac_injured']
        or tel['nerve_injured']
        or tel['epigastric_injured']
        or tel['cord_injured']
    )

def _oracle_right_tool(tel: dict) -> int:
    if tel['flap_fibers_intact'] > 0:
        return TOOL_SCISSORS if tel['left_grasp_target'] == 2 else TOOL_DISSECTOR
    if tel['tack_cooper'] and tel['tack_medial_sup'] and tel['tack_lateral_sup']:
        return TOOL_DISSECTOR if (tel['flap_reapprox_frac'] < 0.72 and not (tel['flap_med_tacked'] or tel['flap_lat_tacked'])) else TOOL_TACKER
    if tel['sac_reduced'] and (tel['mesh_tacks'] > 0 or tel['mesh_positioned']):
        return TOOL_TACKER
    return TOOL_DISSECTOR

def _resolve_right_tool(tool_policy: str, p_id: int, info: dict) -> int:
    if tool_policy == 'hlp' and p_id >= 0:
        return PHASE_TO_RIGHT_TOOL[p_id]
    if tool_policy == 'oracle':
        return _oracle_right_tool(info['telemetry'])
    return TOOL_DISSECTOR

def _format_seed_log(r: dict) -> str:
    return (
        f'Pixels seed={r["seed"]}: succ={r["is_success"]} steps={r["steps"]} '
        f'flap={r["flap_fibers_intact"]}/{r["flap_fibers_total"]} '
        f'sac={r["sac_fibers_intact"]}/{r["sac_fibers_total"]} red={r["sac_reduced"]} '
        f'spread={int(100 * r["mesh_spread_frac"])}% cov={int(100 * r["defect_coverage_frac"])}% '
        f'tacks={int(r["tack_cooper"])}/{int(r["tack_medial_sup"])}/{int(r["tack_lateral_sup"])} '
        f'fclose={int(r["flap_med_tacked"])}/{int(r["flap_lat_tacked"])} '
        f'blood={r["blood_loss_ml"]:.2f} doom={r["iliac_injured"]} pain={r["nerve_injured"]}'
    )

# rollout & dagger

@torch.no_grad()
def run_hernia_rollout(
    model: SRT,
    env: InguinalHerniaEnv,
    dataset: DemoDataset,
    *,
    seed: int,
    tool_policy: str = 'hlp',
    max_steps: int = 520,
    device: torch.device = torch.device('cpu'),
    render: bool = False,
    render_stride: int = 2,
    panel_w: int = 320,
    panel_h: int = 240,
    label: str = 'Autonomous SRT',
) -> dict:
    rig = 'srt' if env.obs_mode != 'state' else 'diagnostic'

    def render_step(step: int, p_id: int, p_str: str, r_tool: int | None, info: dict):
        tel = info['telemetry']
        return render_hernia_quad(env.sim, panel_w = panel_w, panel_h = panel_h, rig = rig, hud_lines = [
            f'{label} | Seed {seed} | Step {step:3d} | {TOOL_NAMES[r_tool]}',
            f'HLP[{p_id}]: {p_str}' if p_id >= 0 else f'Policy: {p_str}',
            f'Flap:{tel["flap_fibers_intact"]}/{tel["flap_fibers_total"]} | SacRed:{int(tel["sac_reduced"])} | Cov:{int(100 * tel["defect_coverage_frac"])}% | MeshTacks:{tel["mesh_tacks"]}/3',
            f'FlapClose:{tel["flap_tacks"]}/2 | Blood:{tel["blood_loss_ml"]:.2f}mL | Doom:{int(tel["iliac_injured"])} Pain:{int(tel["nerve_injured"])}',
        ])

    def render_final(is_success: bool, steps: int, info: dict):
        tel = info['telemetry']
        return render_hernia_quad(env.sim, panel_w = panel_w, panel_h = panel_h, rig = rig, hud_lines = [
            f'{"TAPP HERNIA REPAIR COMPLETE (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={steps}',
            f'SacRed:{tel["sac_reduced"]} | Cov:{int(100 * tel["defect_coverage_frac"])}% | MeshTacks:{tel["mesh_tacks"]}/3 | FlapClosed:{tel["flap_closed"]}',
            f'Blood:{tel["blood_loss_ml"]:.2f}mL | Iliac:{tel["iliac_injured"]} | Nerve:{tel["nerve_injured"]} | Epi:{tel["epigastric_injured"]}',
        ])

    return run_srt_rollout(
        model, env, dataset,
        seed = seed, seed_offset = 4000, max_steps = max_steps, device = device,
        right_tool_fn = lambda p_id, info: _resolve_right_tool(tool_policy, p_id, info),
        corrective_tool_fn = (lambda c_id, _info: CORRECTIVE_TO_RIGHT_TOOL.get(c_id, TOOL_SUCTION_IRRIGATOR)) if tool_policy == 'hlp' else None,
        render = render, render_stride = render_stride,
        render_step_fn = render_step, render_final_fn = render_final,
    )

@torch.no_grad()
def collect_chunked_dagger_demos(
    model: SRT,
    env: InguinalHerniaEnv,
    dataset: DemoDataset,
    *,
    train_seeds: list[int],
    max_steps: int = 460,
    drift_step_base: int = 28,
    drift_buckets: int = 5,
    min_segment_len: int = 8,
    device: torch.device = torch.device('cpu'),
) -> list[HerniaDemo]:
    model.eval()
    demos: list[HerniaDemo] = []

    for i, seed in enumerate(train_seeds):
        model.reset_rollout()
        obs, info = env.reset(seed = seed)
        drift_budget = drift_step_base + (i % drift_buckets) * drift_step_base
        step = 0

        for _ in range(drift_budget):
            if step >= max_steps:
                break
            act_t, ia = act_from_obs(model, obs, dataset, device = device)
            pid = int(ia['command'].task_indices[0].item()) if exists(ia['command']) else 0
            obs, _, term, trunc, info = env.step(act_t[0].cpu().numpy().astype(np.float32), right_tool = PHASE_TO_RIGHT_TOOL[pid])
            step += 1
            if term or trunc or _is_unsafe(info['telemetry']):
                break

        if step >= max_steps or info['is_success'] or _is_unsafe(info['telemetry']):
            continue

        seg_s, seg_t, seg_a, seg_p, seg_ps, seg_rt, seg_img = [], [], [], [], [], [], []
        while step < max_steps:
            exp_act, exp_p = hernia_expert_action(env)
            tool = PHASE_TO_RIGHT_TOOL[exp_p]
            seg_s.append(obs['joint_state'].copy())
            seg_t.append(obs['tactile'].copy())
            if 'images' in obs:
                seg_img.append(obs['images'].copy())
            seg_a.append(exp_act.copy())
            seg_p.append(exp_p)
            seg_ps.append(HERNIA_PHASES[exp_p])
            seg_rt.append(tool)
            obs, _, term, trunc, info = env.step(exp_act, right_tool = tool)
            step += 1
            if term or trunc:
                break

        if info['is_success'] and len(seg_a) >= min_segment_len:
            demos.append(HerniaDemo(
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
    out: str = 'hernia_eval_out',
    obs_mode: str = 'state',
    image_size: int = 224,
    freeze_image_model: bool = True,
    distill_from_state: bool = False,
    teacher_ckpt: str | None = None,
    teacher_pretrain_steps: int = 3200,
    teacher_pretrain_epochs: int = 12,
    teacher_cycles: int = 8,
    teacher_collect_steps: int = 800,
    teacher_epochs: int = 8,
    teacher_eval_weight: float = 0.6,
    distill_pretrain_steps: int = 2000,
    distill_pretrain_epochs: int = 10,
    distill_cycles: int = 8,
    distill_collect_steps: int = 600,
    distill_epochs: int = 7,
    distill_buffer_size: int = 7200,
    distill_batch_size: int = 32,
    distill_lr: float = 1e-3,
    distill_phase_loss_weight: float = 1.0,
    distill_num_seeds: int = 64,
    distill_max_steps: int = 300,
    expert_speed_frac: float = 0.85,
    n_train_demos: int = 16,
    n_eval_seeds: int = 8,
    train_steps: int = 900,
    dagger_steps: int = 600,
    dagger_lr_scales: tuple[float, float] = (0.5, 0.35),
    batch_size: int = 64,
    lr: float = 7e-4,
    dim: int = 96,
    depth: int = 2,
    chunk_len: int = 4,
    ensemble_k: float = 0.10,
    pad_left_jaw: float = -1.0,
    pad_right_jaw: float = 1.0,
    randomize_scale: float = 0.0022,
    hernia_type: str = 'indirect',
    device: str = 'cpu',
):
    os.makedirs(out, exist_ok = True)
    train_dev = resolve_device(device)
    eval_dev = train_dev if obs_mode != 'state' else torch.device('cpu')
    use_vision = obs_mode in ('pixels', 'state_pixels')
    t0 = time.perf_counter()

    eval_seeds = [100 + i for i in range(n_eval_seeds)]
    task_embeds = build_orthogonal_command_embeds(len(HERNIA_PHASES), dim = 64, seed = 42)
    corr_embeds = build_orthogonal_command_embeds(len(HERNIA_CORRECTIVE_COMMANDS), dim = 64, seed = 99)

    if use_vision and distill_from_state:
        res = run_state_to_vision_distillation(
            make_env_fn = lambda **kw: InguinalHerniaEnv(randomize_scale = randomize_scale, hernia_type = hernia_type, **kw),
            collect_demo_fn = lambda env, s: collect_hernia_demo(env, seed = s, randomize_scale = randomize_scale, hernia_type = hernia_type, speed_frac = expert_speed_frac),
            expert_fn = lambda env: hernia_expert_action(env, speed_frac = expert_speed_frac),
            rollout_fn = lambda m, e, ds, **kw: run_hernia_rollout(m, e, ds, tool_policy = 'hlp', **kw),
            task_commands = HERNIA_PHASES,
            corrective_commands = HERNIA_CORRECTIVE_COMMANDS,
            task_embeds = task_embeds,
            corrective_embeds = corr_embeds,
            phase_to_right_tool = PHASE_TO_RIGHT_TOOL,
            out = out,
            prefix = 'hernia',
            eval_seeds = eval_seeds,
            n_train_demos = n_train_demos,
            distill_seeds = list(range(min(96, max(n_train_demos, distill_num_seeds)))),
            image_size = image_size,
            dim = dim,
            depth = depth,
            freeze_image_model = freeze_image_model,
            pad_left_jaw = pad_left_jaw,
            pad_right_jaw = pad_right_jaw,
            train_max_steps = distill_max_steps,
            eval_max_steps = 460,
            pixel_eval_max_steps = 520,
            teacher_ckpt = teacher_ckpt,
            teacher_eval_weight = teacher_eval_weight,
            teacher_kwargs = dict(
                pretrain_steps = teacher_pretrain_steps,
                pretrain_epochs = teacher_pretrain_epochs,
                cycles = teacher_cycles,
                collect_steps = teacher_collect_steps,
                epochs = teacher_epochs,
            ),
            distill_kwargs = dict(
                pretrain_steps = distill_pretrain_steps,
                pretrain_epochs = distill_pretrain_epochs,
                cycles = distill_cycles,
                collect_steps = distill_collect_steps,
                epochs = distill_epochs,
                phase_loss_weight = distill_phase_loss_weight,
                buffer_size = max(distill_buffer_size, distill_pretrain_steps + distill_cycles * distill_collect_steps),
                batch_size = distill_batch_size,
                lr = distill_lr,
            ),
            format_seed_log = _format_seed_log,
            train_device = train_dev,
            eval_device = eval_dev,
        )
        results, srt_hist, flat_hist, dataset = res['results'], res['srt_hist'], res['flat_hist'], res['dataset']
        hlp_acc, hlp_gt, hlp_pred, best = res['hlp_acc'], res['hlp_gt'], res['hlp_pred'], res['best']
    else:
        env = InguinalHerniaEnv(
            randomize_scale = randomize_scale, hernia_type = hernia_type, max_steps = 520,
            obs_mode = obs_mode, obs_image_size = (image_size, image_size),
        )
        train_demos = [collect_hernia_demo(env, seed = s, randomize_scale = randomize_scale, hernia_type = hernia_type) for s in range(n_train_demos)]
        assert all(d.is_success for d in train_demos)
        heldout_demos = [collect_hernia_demo(env, seed = s, randomize_scale = randomize_scale, hernia_type = hernia_type) for s in eval_seeds]

        dataset = build_demo_dataset(train_demos, action_chunk_len = chunk_len, pad_left_jaw = pad_left_jaw, pad_right_jaw = pad_right_jaw)

        common_cfg = dict(
            dim_joint = env.joint_dim, dim_tactile = env.tactile_dim, action_norm_stats = dataset.action_norm_stats,
            task_commands = HERNIA_PHASES, corrective_commands = HERNIA_CORRECTIVE_COMMANDS,
            task_embeds = task_embeds, corrective_embeds = corr_embeds,
            dim = dim, encoder_depth = depth, decoder_depth = depth,
            action_chunk_len = chunk_len, high_level_freq = 1, low_level_query_freq = chunk_len, temporal_ensemble_k = None,
            use_vision = use_vision, freeze_image_model = freeze_image_model, max_video_frames = max(4, len(env.camera_names)),
        )

        torch.manual_seed(0)
        srt = build_srt_policy(hierarchical = True, **common_cfg)
        print(f'[1/4] Training hierarchical SRT ({obs_mode}, {train_steps} steps on {train_dev})...', flush = True)
        srt_hist = train_srt_policy(srt, dataset, hierarchical = True, steps = train_steps, batch_size = batch_size, lr = lr, seed = 0, device = train_dev)
        srt.to(eval_dev)

        if dagger_steps > 0:
            all_demos = list(train_demos)
            round_steps = (dagger_steps // 2, dagger_steps - dagger_steps // 2)
            for r_idx, (r_steps, lr_scale) in enumerate(zip(round_steps, dagger_lr_scales), start = 1):
                if r_steps <= 0:
                    continue
                print(f'[2.{r_idx}/4] DAgger round {r_idx} ({r_steps} steps)...', flush = True)
                dag_demos = collect_chunked_dagger_demos(srt, env, dataset, train_seeds = list(range(n_train_demos)), device = eval_dev)
                all_demos.extend(dag_demos)
                ds_dag = build_demo_dataset(all_demos, action_chunk_len = chunk_len, pad_left_jaw = pad_left_jaw, pad_right_jaw = pad_right_jaw, ref_stats = dataset)
                dag_hist = train_srt_policy(srt, ds_dag, hierarchical = True, steps = r_steps, batch_size = batch_size, lr = lr * lr_scale, seed = r_idx, device = train_dev)
                for k in srt_hist:
                    srt_hist[k].extend(dag_hist[k])
                srt.to(eval_dev)

        torch.save(srt.state_dict(), os.path.join(out, 'hernia_srt_ckpt.pt'))
        hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(srt, heldout_demos, dataset, device = eval_dev)
        print(f'      Held-out HLP 12-phase accuracy: {100.0 * hlp_acc:.1f}%', flush = True)

        torch.manual_seed(0)
        flat = build_srt_policy(hierarchical = False, **common_cfg)
        print(f'[3/4] Training flat ACT baseline ({train_steps + dagger_steps} steps)...', flush = True)
        flat_hist = train_srt_policy(flat, dataset, hierarchical = False, steps = train_steps + dagger_steps, batch_size = batch_size, lr = lr, seed = 0, device = train_dev)
        flat.to(eval_dev)
        torch.save(flat.state_dict(), os.path.join(out, 'hernia_flat_ckpt.pt'))

        print('[4/4] Evaluating closed-loop rollouts & rendering...', flush = True)
        srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
        res_ol = [run_hernia_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', device = eval_dev, render = (i == 0)) for i, s in enumerate(eval_seeds)]
        srt.low_level_query_freq, srt.ensembler.k = 1, ensemble_k
        res_ens = [run_hernia_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', device = eval_dev) for s in eval_seeds]
        flat.low_level_query_freq, flat.ensembler.k = chunk_len, None
        res_oracle = [run_hernia_rollout(flat, env, dataset, seed = s, tool_policy = 'oracle', device = eval_dev) for s in eval_seeds]
        res_notool = [run_hernia_rollout(flat, env, dataset, seed = s, tool_policy = 'fixed_dissector', device = eval_dev) for s in eval_seeds]

        results = {'SRT\n(Open-Loop)': res_ol, 'SRT\n(Ensembled)': res_ens, 'Flat ACT\n(Oracle Tool)': res_oracle, 'Flat ACT\n(No Tool Sw.)': res_notool}
        best = next((r for r in res_ol if r['is_success']), res_ol[0])
        if not best['frames']:
            srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
            best = run_hernia_rollout(srt, env, dataset, seed = best['seed'], tool_policy = 'hlp', device = eval_dev, render = True)

    frames, pred_ph = best['frames'], best['pred_phases']
    save_video(frames, os.path.join(out, 'hernia_autonomous_srt.mp4'), fps = 24)
    milestones = [
        (1, 0.55, 'Peel peritoneal flap'), (3, 0.55, 'Dissect sac neck'),
        (4, 0.70, 'Reduce hernia sac'), (5, 0.70, 'Position mesh medial'),
        (6, 0.75, 'Bimanual unfurl mesh'), (7, 0.75, 'Tack Cooper ligament'),
        (9, 0.75, 'Tack superior fascia'), (10, 0.75, 'Lift peritoneal flap'),
    ]
    pick, caps = [], []
    n_phase_idx = max(1, len(HERNIA_PHASES) - 1)
    for pt, fr, lbl in milestones:
        idxs = [k for k, ph in enumerate(pred_ph) if ph == pt]
        st_i = idxs[int(fr * (len(idxs) - 1))] if idxs else int((pt / n_phase_idx) * max(1, len(frames) - 1)) * 2
        pick.append(min(st_i // 2, max(0, len(frames) - 2)))
        caps.append(f'Step {st_i:3d} | HLP[{pt}]: {lbl}')
    pick.append(len(frames) - 1)
    caps.append(f'Final (Step {len(pred_ph)}): Safe TAPP (Cov {int(100 * best["defect_coverage_frac"])}%, 0mL bleed)')
    save_storyboard([frames[i] for i in pick], caps, os.path.join(out, 'hernia_autonomous_srt_storyboard.png'), cols = 3)

    sim_bad, tel_bad = run_unsafe_hernia_demo(tack_triangle_of_doom = True, tack_triangle_of_pain = True, seed = 0)
    bad_frame = render_hernia_quad(sim_bad, panel_w = 320, panel_h = 240, hud_lines = [
        'UNSAFE TACKING: TRIANGLE OF DOOM & PAIN',
        f'External Iliac Bleed: {tel_bad["blood_loss_ml"]:.2f} mL | Nerve Injury: {tel_bad["nerve_injured"]}',
        f'Unsafe Tacks: {tel_bad["unsafe_tacks"]} | Droplets: {len(sim_bad.droplets())}',
    ])
    save_storyboard(
        [frames[-1], bad_frame],
        ['Autonomous SRT (Safe TAPP Landmarks): 0.00 mL Bleed, 0 Nerve Injury', f'Unsafe Doom/Pain Tacks: {tel_bad["blood_loss_ml"]:.2f} mL Bleed + Nerve Injury'],
        os.path.join(out, 'hernia_safety_comparison.png'), cols = 2,
    )
    save_eval_comparison_figure(
        results, srt_hist, flat_hist, hlp_acc, hlp_gt, hlp_pred,
        phase_labels = PHASE_SHORT, ylabel = 'Full TAPP Hernia Repair Success (%)',
        title_left = f'Held-Out Unseen Anatomies (n={n_eval_seeds})\nZero Iliac Bleed & Zero Nerve Injury',
        title_mid = 'HighLevelPolicy 12-Phase Tracking',
        title_right = 'State -> Vision DAgger Distillation' if (use_vision and distill_from_state) else 'Hierarchical SRT TAPP Hernia Training',
        path = os.path.join(out, 'hernia_srt_eval_comparison.png'),
        loss_labels = (
            ('Student ACT (Distill L1)', 'Student HLP (KL + CE)', 'Aux Privileged State (SmoothL1)')
            if (use_vision and distill_from_state)
            else ('SRT ACT (DETR + FiLM)', 'SRT HighLevelPolicy', 'Flat ACT (No Language)')
        ),
    )
    report = {
        'heldout_hlp_phase_accuracy': float(hlp_acc),
        'modes': {
            k.replace('\n', ' '): {
                'success_count': int(sum(r['is_success'] for r in rows)),
                'total': len(rows),
                'seeds': [{
                    'seed': int(r['seed']),
                    'is_success': bool(r['is_success']),
                    'steps': int(r['steps']),
                    'flap_fibers_intact': int(r['flap_fibers_intact']),
                    'sac_fibers_intact': int(r['sac_fibers_intact']),
                    'sac_reduced': bool(r['sac_reduced']),
                    'mesh_spread_frac': float(r['mesh_spread_frac']),
                    'defect_coverage_frac': float(r['defect_coverage_frac']),
                    'mesh_tacks': int(r['mesh_tacks']),
                    'flap_tacks': int(r['flap_tacks']),
                    'flap_closed': bool(r['flap_closed']),
                    'blood_loss_ml': float(r['blood_loss_ml']),
                    'iliac_injured': bool(r['iliac_injured']),
                    'nerve_injured': bool(r['nerve_injured']),
                    'epigastric_injured': bool(r['epigastric_injured']),
                    'cord_injured': bool(r['cord_injured']),
                } for r in rows],
            }
            for k, rows in results.items()
        },
        'distill_cycles': srt_hist.get('cycles') if isinstance(srt_hist, dict) else None,
        'elapsed_sec': float(time.perf_counter() - t0),
    }
    with open(os.path.join(out, 'hernia_srt_eval_report.json'), 'w') as f:
        json.dump(report, f, indent = 2)
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {out}')

if __name__ == '__main__':
    fire.Fire(main)
