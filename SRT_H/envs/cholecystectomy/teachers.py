"""Closed-loop 12-phase cholecystectomy teacher, reactive DAgger expert, and unsafe-cut demo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from SRT_H.envs.cholecystectomy.engine import CholeSim, TOOL_NAMES, TOOL_SCISSORS
from SRT_H.envs.cholecystectomy.env import CHOLE_PHASES, CholecystectomyEnv, PHASE_TO_RIGHT_TOOL
from SRT_H.envs.common import quat_rotate


@dataclass
class CholeDemo:
    states: np.ndarray
    tactiles: np.ndarray
    actions: np.ndarray
    phase_ids: np.ndarray
    phases: list[str]
    right_tools: np.ndarray
    is_success: bool
    metrics: dict
    frames: list[np.ndarray]


def collect_chole_demo(
    env: CholecystectomyEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0025,
    render_fn: Callable[[CholeSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> CholeDemo:
    env = env or CholecystectomyEnv(randomize_scale = randomize_scale, max_steps = 380)
    obs, last_info = env.reset(seed = seed)
    sim = env.sim

    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    l_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.013]))
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
    left_for_tip = lambda p: p - l_off
    right_for_tip = lambda p: p - r_off

    states, tactiles, actions, phase_ids, phases, right_tools, frames = [], [], [], [], [], [], []
    done, is_success, step_idx = False, False, 0

    def step_to(p_l_tgt, j_l: float, p_r_tgt, j_r: float, phase_id: int, n_steps: int):
        nonlocal obs, done, is_success, last_info, step_idx
        p_l0, p_r0 = env._inst_pos[0].copy(), env._inst_pos[1].copy()
        tool = PHASE_TO_RIGHT_TOOL[phase_id]
        env.set_right_tool(tool)
        phase_str = CHOLE_PHASES[phase_id]

        for k in range(1, n_steps + 1):
            if done:
                return
            a = k / n_steps
            act = env.compute_relative_action((p_l0 * (1 - a) + p_l_tgt * a, q_l, j_l), (p_r0 * (1 - a) + p_r_tgt * a, q_r, j_r))
            states.append(obs['joint_state'].copy())
            tactiles.append(obs['tactile'].copy())
            actions.append(act.copy())
            phase_ids.append(phase_id)
            phases.append(phase_str)
            right_tools.append(tool)

            obs, _rew, term, trunc, last_info = env.step(act, right_tool = tool)
            if render_fn is not None and (step_idx % render_stride == 0):
                tel = last_info['telemetry']
                frames.append(render_fn(sim, [
                    f'Cholecystectomy Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                    f'Phase {phase_id}: {phase_str}',
                    f'Fascia: {tel["calot_fibers_intact"]}/{tel["calot_fibers_total"]} | Clips D/A: {tel["duct_clips"]}/{tel["artery_clips"]} | Bed: {tel["bed_fibers_intact"]}/{tel["bed_fibers_total"]}',
                    f'Blood: {tel["blood_loss_ml"]:.2f}mL | Bile: {tel["bile_leak_ml"]:.2f}mL | CBD: {tel["cbd_injured"]}',
                ]))
            step_idx += 1
            if term or trunc:
                done, is_success = True, bool(last_info['is_success'])
                return

    # Phase 0: Grasp & retract gallbladder infundibulum
    gb_com, gb_neck = sim.gb_com_and_neck()
    grasp_pt = 0.55 * gb_neck + 0.45 * gb_com + np.array([0.0, -0.002, 0.0])
    p_r_park = env._inst_pos[1].copy()
    step_to(left_for_tip(grasp_pt), 1.0, p_r_park, 1.0, 0, 14)
    step_to(left_for_tip(grasp_pt), 0.0, p_r_park, 1.0, 0, 5)
    p_l_retract = left_for_tip(grasp_pt + np.array([0.0055, -0.0025, 0.0035]))
    step_to(p_l_retract, 0.0, p_r_park, 1.0, 0, 14)

    # Phase 1: Dissect Calot's triangle fascia
    duct_pts, art_pts = sim.vessel_state(1)['pos'], sim.vessel_state(2)['pos']
    calot_l, calot_r = 0.5 * (duct_pts[3] + art_pts[3]), 0.5 * (duct_pts[12] + art_pts[12])
    step_to(p_l_retract, 0.0, right_for_tip(calot_l + np.array([0.0, -0.005, 0.0])), 1.0, 1, 9)
    step_to(p_l_retract, 0.0, right_for_tip(calot_l), 0.0, 1, 5)
    step_to(p_l_retract, 0.0, right_for_tip(calot_r), 0.0, 1, 16)

    def clip_vessel(vid: int, ph_ids: tuple[int, int, int]):
        key = 'duct_clips' if vid == 1 else 'artery_clips'
        for clip_num, (node_i, ph_id) in enumerate(zip((4, 7, 12), ph_ids), start = 1):
            if done:
                return
            step_to(p_l_retract, 0.0, env._inst_pos[1] + np.array([0.0, -0.008, -0.002]), 1.0, ph_id, 5)
            tgt = sim.vessel_state(vid)['pos'][node_i].copy()
            step_to(p_l_retract, 0.0, right_for_tip(tgt + np.array([0.0, -0.008, -0.002])), 1.0, ph_id, 7)
            step_to(p_l_retract, 0.0, right_for_tip(tgt), 1.0, ph_id, 6)
            for _ in range(7):
                if done or last_info['telemetry'][key] >= clip_num:
                    break
                step_to(p_l_retract, 0.0, right_for_tip(tgt), 0.0, ph_id, 1)

    def cut_vessel(vid: int, ph_id: int):
        key = 'duct_cut' if vid == 1 else 'artery_cut'
        step_to(p_l_retract, 0.0, env._inst_pos[1] + np.array([0.0, -0.009, -0.002]), 1.0, ph_id, 5)
        pts = sim.vessel_state(vid)['pos']
        cut_pt = 0.5 * (pts[9] + pts[10])
        step_to(p_l_retract, 0.0, right_for_tip(cut_pt + np.array([0.0, -0.009, -0.002])), 1.0, ph_id, 7)
        step_to(p_l_retract, 0.0, right_for_tip(cut_pt), 1.0, ph_id, 6)
        for _ in range(7):
            if done or last_info['telemetry'][key]:
                break
            step_to(p_l_retract, 0.0, right_for_tip(cut_pt), 0.0, ph_id, 1)

    # Phases 2..9: Clip & divide cystic duct then cystic artery
    clip_vessel(1, (2, 3, 4))
    cut_vessel(1, 5)
    clip_vessel(2, (6, 7, 8))
    cut_vessel(2, 9)

    # Phase 10: Dissect liver-bed serosa
    p_l_bed = left_for_tip(grasp_pt + np.array([0.0065, -0.0065, 0.0050]))
    step_to(p_l_bed, 0.0, env._inst_pos[1] + np.array([0.0, -0.008, -0.002]), 1.0, 10, 8)
    gb_now, _ = sim.gb_com_and_neck()
    p_a = np.array([gb_now[0] - 0.015, gb_now[1] + 0.008, gb_now[2] - 0.001])
    p_b = np.array([gb_now[0] + 0.017, gb_now[1] + 0.008, gb_now[2] + 0.001])
    step_to(p_l_bed, 0.0, right_for_tip(p_a + np.array([0.0, -0.007, 0.0])), 1.0, 10, 8)
    step_to(p_l_bed, 0.0, right_for_tip(p_a), 0.0, 10, 5)
    step_to(p_l_bed, 0.0, right_for_tip(p_b), 0.0, 10, 20)

    # Phase 11: Extract gallbladder
    p_l_ext = left_for_tip(grasp_pt + np.array([0.016, -0.010, 0.016]))
    p_r_clr = right_for_tip(np.array([-0.014, -0.016, 0.016]) + env._anatomy_offset)
    step_to(p_l_ext, 0.0, p_r_clr, 1.0, 11, 24)
    step_to(p_l_ext, 0.0, p_r_clr, 1.0, 11, 6)

    tel_final = last_info['telemetry']
    if render_fn is not None:
        frames.append(render_fn(sim, [
            f'{"PROCEDURE COMPLETE" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={step_idx}',
            f'Duct Clean: {tel_final["duct_cleanly_divided"]} ({tel_final["duct_clips"]}) | Artery Clean: {tel_final["artery_cleanly_divided"]} ({tel_final["artery_clips"]})',
            f'Blood: {tel_final["blood_loss_ml"]:.2f}mL | Bile: {tel_final["bile_leak_ml"]:.2f}mL | Ext: {tel_final["gb_extraction_mm"]:.1f}mm',
        ]))

    return CholeDemo(
        states = np.asarray(states, dtype = np.float32),
        tactiles = np.asarray(tactiles, dtype = np.float32),
        actions = np.asarray(actions, dtype = np.float32),
        phase_ids = np.asarray(phase_ids, dtype = np.int64),
        phases = phases,
        right_tools = np.asarray(right_tools, dtype = np.int64),
        is_success = is_success,
        metrics = {'seed': seed, 'steps': len(actions), 'is_success': is_success, **tel_final},
        frames = frames,
    )


def live_chole_phase(tel: dict) -> int:
    if (not tel['left_grasping']) or tel['gb_retraction_mm'] < 3.4:
        return 0
    if tel['calot_fibers_intact'] > 0:
        return 1
    if tel['duct_clips'] < 3:
        return 2 + tel['duct_clips']
    if not tel['duct_cut']:
        return 5
    if tel['artery_clips'] < 3:
        return 6 + tel['artery_clips']
    if not tel['artery_cut']:
        return 9
    return 10 if tel['bed_fibers_intact'] > 0 else 11


def chole_expert_action(env: CholecystectomyEnv) -> tuple[np.ndarray, int]:
    """Reactive closed-loop surgical supervisor from any drifted state (for DAgger)."""
    sim = env.sim
    tel = sim.telemetry()
    phase = live_chole_phase(tel)
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    l_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.013]))
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
    tip_l, tip_r = sim.instrument_state(0)['tip'], sim.instrument_state(1)['tip']

    gb_com, gb_neck = sim.gb_com_and_neck()
    grasp_pt = 0.55 * gb_neck + 0.45 * gb_com + np.array([0.0, -0.002, 0.0])
    base_neck = np.array([0.014, 0.001, 0.025]) + env._anatomy_offset

    if phase == 0:
        tl_tgt = grasp_pt if not tel['left_grasping'] else base_neck + np.array([0.0055, -0.0025, 0.0035])
        jl = 0.0 if (tel['left_grasping'] or np.linalg.norm(tip_l - grasp_pt) < 0.005) else 1.0
    elif phase < 10:
        tl_tgt, jl = base_neck + np.array([0.0055, -0.0025, 0.0035]), 0.0
    elif phase == 10:
        tl_tgt, jl = base_neck + np.array([0.0065, -0.0065, 0.0050]), 0.0
    else:
        tl_tgt, jl = base_neck + np.array([0.018, -0.010, 0.018]), 0.0

    tr_tgt, jr = tip_r.copy(), 1.0
    if phase == 0:
        tr_tgt = np.array([-0.012, -0.014, 0.015]) + env._anatomy_offset
    elif phase in (1, 10):
        fibs = sim.fibers()
        mask = fibs['intact'] & (fibs['kind'] == (0 if phase == 1 else 1))
        if np.any(mask):
            mids = fibs['ab'][mask].mean(axis = 1)
            tr_tgt = mids[int(np.argmin(mids[:, 0]))]
            jr = 0.0 if np.linalg.norm(tip_r - tr_tgt) < (0.006 if phase == 1 else 0.009) else 1.0
    elif phase in (2, 3, 4, 5, 6, 7, 8, 9):
        vid = 1 if phase <= 5 else 2
        pts = sim.vessel_state(vid)['pos']
        tgt = 0.5 * (pts[9] + pts[10]) if phase in (5, 9) else pts[{2: 4, 3: 7, 4: 12, 6: 4, 7: 7, 8: 12}[phase]]
        if float(np.linalg.norm(tip_r - tgt)) > 0.0038:
            tr_tgt = np.array([tgt[0], tgt[1] - 0.008, tgt[2] - 0.002]) if (abs(tip_r[0] - tgt[0]) > 0.0045 and tip_r[1] > tgt[1] - 0.005) else tgt
            jr = 1.0
        else:
            tr_tgt, jr = tgt, 0.0
    else:
        tr_tgt = np.array([-0.014, -0.016, 0.016]) + env._anatomy_offset

    def clamp_step(cur, des):
        d = des - cur
        dn = np.linalg.norm(d)
        return cur + d * (env.pos_step_scale / dn) if dn > env.pos_step_scale else des

    return env.compute_relative_action(
        (clamp_step(env._inst_pos[0], tl_tgt - l_off), q_l, jl),
        (clamp_step(env._inst_pos[1], tr_tgt - r_off), q_r, jr),
    ), phase


def run_unsafe_cut_demo(*, cut_artery: bool = True, cut_duct: bool = True, seed: int = 0) -> tuple[CholeSim, dict]:
    """Cut unclipped cystic vessels to verify physical pulsatile hemorrhage & bile leak."""
    env = CholecystectomyEnv(randomize_scale = 0.0, max_steps = 160)
    env.reset(seed = seed)
    sim = env.sim
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    l_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.013]))
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))

    gb_com, gb_neck = sim.gb_com_and_neck()
    grasp_pt = 0.55 * gb_neck + 0.45 * gb_com

    def move(pl, jl, pr, jr, n):
        p0, r0 = env._inst_pos[0].copy(), env._inst_pos[1].copy()
        for k in range(1, n + 1):
            a = k / n
            env.step(env.compute_relative_action((p0 * (1 - a) + pl * a, q_l, jl), (r0 * (1 - a) + pr * a, q_r, jr)), right_tool = TOOL_SCISSORS)

    p_l = grasp_pt - l_off
    p_l_ret = (grasp_pt + np.array([0.005, -0.002, 0.003])) - l_off
    move(p_l, 1.0, env._inst_pos[1].copy(), 1.0, 10)
    move(p_l, 0.0, env._inst_pos[1].copy(), 1.0, 4)
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 10)

    for active, vid in ((cut_artery, 2), (cut_duct, 1)):
        if active:
            pts = sim.vessel_state(vid)['pos']
            cut_pt = 0.5 * (pts[8] + pts[9]) - r_off
            move(p_l_ret, 0.0, cut_pt, 1.0, 10)
            move(p_l_ret, 0.0, cut_pt, 0.0, 4)
            move(p_l_ret, 0.0, cut_pt + np.array([0.0, -0.010, -0.004]), 1.0, 6)

    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 40)
    return sim, sim.telemetry()
