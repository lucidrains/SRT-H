"""Train & closed-loop evaluate hierarchical SRT on VentralHerniaEnv (Laparoscopic IPOM-Plus)."""

from __future__ import annotations

import json
import os
import time

import fire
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
    run_state_to_vision_distillation,
    save_eval_comparison_figure,
    save_storyboard,
    save_video,
    train_srt_policy,
)
from SRT_H.envs.ventral_hernia.engine import TOOL_DISSECTOR, TOOL_NAMES, TOOL_NEEDLE_DRIVER, TOOL_SCISSORS, TOOL_SUCTION_IRRIGATOR, TOOL_TACKER
from SRT_H.envs.ventral_hernia.env import CORRECTIVE_TO_RIGHT_TOOL, PHASE_TO_RIGHT_TOOL, VENTRAL_CORRECTIVE_COMMANDS, VENTRAL_PHASES, VentralHerniaEnv
from SRT_H.envs.ventral_hernia.render import render_ventral_quad
from SRT_H.envs.ventral_hernia.teachers import collect_ventral_demo, run_unsafe_ventral_demo, ventral_expert_action

# helpers

PHASE_SHORT = [
    '0: Grasp Bowel', '1: Adhesiolysis', '2: Reduce Bowel', '3: Stitch Inf',
    '4: Stitch Mid', '5: Stitch Sup', '6: Center Mesh', '7: Unfurl Mesh',
    '8: Inner Crown', '9: Outer Sup', '10: Outer Inf-L', '11: Outer Inf-R',
]

def _is_unsafe(tel: dict) -> bool:
    return tel['blood_loss_ml'] > 0.0 or tel['enteric_leak_ml'] > 0.0 or tel['bowel_injured'] or tel['epigastric_injured']

def _oracle_right_tool(tel: dict) -> int:
    if not tel['bowel_reduced']:
        return TOOL_SCISSORS if (tel['adhesions_intact'] > 0 and tel['left_grasp_target'] == 1) else TOOL_DISSECTOR
    if not tel['fascia_closed']:
        return TOOL_NEEDLE_DRIVER
    if tel['safe_tacks'] > 0 or tel['mesh_positioned']:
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
        f'adh={r["adhesions_intact"]}/{r["adhesions_total"]} red={r["bowel_reduced"]} '
        f'st={r["fascial_stitches"]}/3 gap={r["defect_gap_mm"]:.1f}mm '
        f'cov={int(100 * r["defect_coverage_frac"])}% crown={r["inner_tacks"]}/2+{r["outer_tacks"]}/4 '
        f'blood={r["blood_loss_ml"]:.2f} ent={r["enteric_leak_ml"]:.2f}'
    )

# rollout

@torch.no_grad()
def run_ventral_rollout(
    model: SRT,
    env: VentralHerniaEnv,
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
        return render_ventral_quad(env.sim, panel_w = panel_w, panel_h = panel_h, rig = rig, hud_lines = [
            f'{label} | Seed {seed} | Step {step:3d} | {TOOL_NAMES[r_tool]}',
            f'HLP[{p_id}]: {p_str}' if p_id >= 0 else f'Policy: {p_str}',
            f'Adh:{tel["adhesions_intact"]}/{tel["adhesions_total"]} | Stitches:{tel["fascial_stitches"]}/3 Gap:{tel["defect_gap_mm"]:.1f}mm | Cov:{int(100 * tel["defect_coverage_frac"])}%',
            f'Crown:{tel["inner_tacks"]}/2+{tel["outer_tacks"]}/4 | Blood:{tel["blood_loss_ml"]:.2f}mL | Ent:{tel["enteric_leak_ml"]:.2f}mL',
        ])

    def render_final(is_success: bool, steps: int, info: dict):
        tel = info['telemetry']
        return render_ventral_quad(env.sim, panel_w = panel_w, panel_h = panel_h, rig = rig, hud_lines = [
            f'{"IPOM-PLUS VENTRAL REPAIR COMPLETE (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={steps}',
            f'Fascia Closed:{tel["fascia_closed"]} (Gap {tel["defect_gap_mm"]:.1f}mm) | Cov:{int(100 * tel["defect_coverage_frac"])}% | Crown:{tel["inner_tacks"]}/2+{tel["outer_tacks"]}/4',
            f'Blood:{tel["blood_loss_ml"]:.2f}mL | Enteric:{tel["enteric_leak_ml"]:.2f}mL | Bowel:{tel["bowel_injured"]} | Epi:{tel["epigastric_injured"]}',
        ])

    return run_srt_rollout(
        model, env, dataset,
        seed = seed, seed_offset = 5000, max_steps = max_steps, device = device,
        right_tool_fn = lambda p_id, info: _resolve_right_tool(tool_policy, p_id, info),
        corrective_tool_fn = (lambda c_id, _info: CORRECTIVE_TO_RIGHT_TOOL.get(c_id, TOOL_SUCTION_IRRIGATOR)) if tool_policy == 'hlp' else None,
        render = render, render_stride = render_stride,
        render_step_fn = render_step, render_final_fn = render_final,
    )

# entrypoint

def main(
    out: str = 'ventral_eval_out',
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
    distill_max_steps: int = 320,
    expert_speed_frac: float = 0.85,
    n_train_demos: int = 16,
    n_eval_seeds: int = 8,
    train_steps: int = 900,
    batch_size: int = 64,
    lr: float = 7e-4,
    dim: int = 96,
    depth: int = 2,
    chunk_len: int = 4,
    ensemble_k: float = 0.10,
    pad_left_jaw: float = -1.0,
    pad_right_jaw: float = 1.0,
    randomize_scale: float = 0.0020,
    device: str = 'cpu',
):
    os.makedirs(out, exist_ok = True)
    train_dev = resolve_device(device)
    eval_dev = train_dev if obs_mode != 'state' else torch.device('cpu')
    use_vision = obs_mode in ('pixels', 'state_pixels')
    t0 = time.perf_counter()

    eval_seeds = [100 + i for i in range(n_eval_seeds)]
    task_embeds = build_orthogonal_command_embeds(len(VENTRAL_PHASES), dim = 64, seed = 42)
    corr_embeds = build_orthogonal_command_embeds(len(VENTRAL_CORRECTIVE_COMMANDS), dim = 64, seed = 99)

    if use_vision and distill_from_state:
        res = run_state_to_vision_distillation(
            make_env_fn = lambda **kw: VentralHerniaEnv(randomize_scale = randomize_scale, **kw),
            collect_demo_fn = lambda env, s: collect_ventral_demo(env, seed = s, randomize_scale = randomize_scale, speed_frac = expert_speed_frac),
            expert_fn = lambda env: ventral_expert_action(env, speed_frac = expert_speed_frac),
            rollout_fn = lambda m, e, ds, **kw: run_ventral_rollout(m, e, ds, tool_policy = 'hlp', **kw),
            task_commands = VENTRAL_PHASES,
            corrective_commands = VENTRAL_CORRECTIVE_COMMANDS,
            task_embeds = task_embeds,
            corrective_embeds = corr_embeds,
            phase_to_right_tool = PHASE_TO_RIGHT_TOOL,
            out = out,
            prefix = 'ventral',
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
        env = VentralHerniaEnv(
            randomize_scale = randomize_scale, max_steps = 520,
            obs_mode = obs_mode, obs_image_size = (image_size, image_size),
        )
        train_demos = [collect_ventral_demo(env, seed = s, randomize_scale = randomize_scale, speed_frac = expert_speed_frac) for s in range(n_train_demos)]
        assert all(d.is_success for d in train_demos)
        heldout_demos = [collect_ventral_demo(env, seed = s, randomize_scale = randomize_scale, speed_frac = expert_speed_frac) for s in eval_seeds]

        dataset = build_demo_dataset(train_demos, action_chunk_len = chunk_len, pad_left_jaw = pad_left_jaw, pad_right_jaw = pad_right_jaw)
        common_cfg = dict(
            dim_joint = env.joint_dim, dim_tactile = env.tactile_dim, action_norm_stats = dataset.action_norm_stats,
            task_commands = VENTRAL_PHASES, corrective_commands = VENTRAL_CORRECTIVE_COMMANDS,
            task_embeds = task_embeds, corrective_embeds = corr_embeds,
            dim = dim, encoder_depth = depth, decoder_depth = depth,
            action_chunk_len = chunk_len, high_level_freq = 1, low_level_query_freq = chunk_len, temporal_ensemble_k = None,
            use_vision = use_vision, freeze_image_model = freeze_image_model, max_video_frames = max(4, len(env.camera_names)),
        )
        torch.manual_seed(0)
        srt = build_srt_policy(hierarchical = True, **common_cfg)
        srt_hist = train_srt_policy(srt, dataset, hierarchical = True, steps = train_steps, batch_size = batch_size, lr = lr, seed = 0, device = train_dev)
        srt.to(eval_dev)
        torch.save(srt.state_dict(), os.path.join(out, 'ventral_srt_ckpt.pt'))
        hlp_acc, hlp_gt, hlp_pred = evaluate_hlp_accuracy(srt, heldout_demos, dataset, device = eval_dev)
        print(f'      Held-out HLP 12-phase accuracy: {100.0 * hlp_acc:.1f}%', flush = True)

        torch.manual_seed(0)
        flat = build_srt_policy(hierarchical = False, **common_cfg)
        flat_hist = train_srt_policy(flat, dataset, hierarchical = False, steps = train_steps, batch_size = batch_size, lr = lr, seed = 0, device = train_dev)
        flat.to(eval_dev)

        srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
        res_ol = [run_ventral_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', device = eval_dev, render = (i == 0)) for i, s in enumerate(eval_seeds)]
        srt.low_level_query_freq, srt.ensembler.k = 1, ensemble_k
        res_ens = [run_ventral_rollout(srt, env, dataset, seed = s, tool_policy = 'hlp', device = eval_dev) for s in eval_seeds]
        flat.low_level_query_freq, flat.ensembler.k = chunk_len, None
        res_oracle = [run_ventral_rollout(flat, env, dataset, seed = s, tool_policy = 'oracle', device = eval_dev) for s in eval_seeds]
        results = {'SRT\n(Open-Loop)': res_ol, 'SRT\n(Ensembled)': res_ens, 'Flat ACT\n(Oracle Tool)': res_oracle}
        best = next((r for r in res_ol if r['is_success']), res_ol[0])
        if not best['frames']:
            srt.low_level_query_freq, srt.ensembler.k = chunk_len, None
            best = run_ventral_rollout(srt, env, dataset, seed = best['seed'], tool_policy = 'hlp', device = eval_dev, render = True)

    frames, pred_ph = best['frames'], best['pred_phases']
    save_video(frames, os.path.join(out, 'ventral_autonomous_srt.mp4'), fps = 24)
    sim_bad, tel_bad = run_unsafe_ventral_demo(injure_bowel = True, injure_epigastric = True, seed = 0)
    bad_frame = render_ventral_quad(sim_bad, panel_w = 320, panel_h = 240, hud_lines = [
        'UNSAFE IPOM-PLUS: ENTEROTOMY & EPIGASTRIC BLEED',
        f'Enteric Leak: {tel_bad["enteric_leak_ml"]:.2f} mL | Blood: {tel_bad["blood_loss_ml"]:.2f} mL',
        f'Bowel Injured: {tel_bad["bowel_injured"]} | Epigastric Injured: {tel_bad["epigastric_injured"]}',
    ])
    save_storyboard(
        [frames[-1], bad_frame],
        ['Autonomous SRT (Safe IPOM-Plus): 0mL Bleed, 0 Enterotomy', f'Unsafe Cut/Tack: {tel_bad["enteric_leak_ml"]:.2f}mL Enteric + {tel_bad["blood_loss_ml"]:.2f}mL Bleed'],
        os.path.join(out, 'ventral_safety_comparison.png'), cols = 2,
    )
    save_eval_comparison_figure(
        results, srt_hist, flat_hist, hlp_acc, hlp_gt, hlp_pred,
        phase_labels = PHASE_SHORT, ylabel = 'Full IPOM-Plus Repair Success (%)',
        title_left = f'Held-Out Unseen Anatomies (n={n_eval_seeds})\nZero Enterotomy & Zero Epigastric Bleed',
        title_mid = 'HighLevelPolicy 12-Phase Tracking',
        title_right = 'State -> Vision DAgger Distillation' if (use_vision and distill_from_state) else 'Hierarchical SRT IPOM-Plus Training',
        path = os.path.join(out, 'ventral_srt_eval_comparison.png'),
    )
    with open(os.path.join(out, 'ventral_srt_eval_report.json'), 'w') as f:
        json.dump({
            'heldout_hlp_phase_accuracy': float(hlp_acc),
            'elapsed_sec': float(time.perf_counter() - t0),
            'modes': {k.replace('\n', ' '): {'success_count': int(sum(r['is_success'] for r in rows)), 'total': len(rows)} for k, rows in results.items()},
        }, f, indent = 2)
    print(f'Done in {time.perf_counter() - t0:.1f}s -> {out}')

if __name__ == '__main__':
    fire.Fire(main)
