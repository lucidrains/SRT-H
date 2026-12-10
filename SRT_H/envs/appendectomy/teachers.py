from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from SRT_H.envs.appendectomy.engine import AppendSim, TOOL_CAUTERY, TOOL_DISSECTOR, TOOL_NAMES, TOOL_SCISSORS
from SRT_H.envs.appendectomy.env import APPEND_PHASES, AppendectomyEnv, PHASE_TO_RIGHT_TOOL
from SRT_H.envs.common import quat_rotate

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

@dataclass
class AppendDemo:
    states: np.ndarray
    tactiles: np.ndarray
    actions: np.ndarray
    phase_ids: np.ndarray
    phases: list[str]
    right_tools: np.ndarray
    is_success: bool
    metrics: dict
    frames: list[np.ndarray]

# phase & expert controller

def live_append_phase(tel: dict) -> int:
    if tel['base_cut']:
        return 10 if not tel['appendix_in_bag'] else 11
    if not tel['left_grasping'] or (tel['window_fibers_intact'] == tel['window_fibers_total'] and tel['app_retraction_mm'] < 2.2):
        return 0
    if tel['window_fibers_intact'] > 0:
        return 1
    if not tel['artery_prox_sealed']:
        return 2
    if not tel['artery_dist_sealed']:
        return 3
    if not tel['artery_cut']:
        return 4
    if tel['leaf_fibers_intact'] > 0:
        return 5
    if tel['base_loops'] < 3:
        return 6 + tel['base_loops']
    return 9

def append_expert_action(env: AppendectomyEnv, *, speed_frac: float = 0.42) -> tuple[np.ndarray, int]:
    sim = env.sim
    tel = sim.telemetry()
    phase = live_append_phase(tel)
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    l_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.013]))
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
    tip_l, tip_r = sim.instrument_state(0)['tip'], sim.instrument_state(1)['tip']

    app_com, app_tip, _ = sim.appendix_pose()
    grasp_pt = 0.55 * app_com + 0.45 * app_tip
    hold_pt = np.array([0.034, -0.003, 0.039]) + env._anatomy_offset
    bag = sim.endobag_state()

    # left arm

    if phase == 0:
        tl_tgt = grasp_pt if not tel['left_grasping'] else hold_pt
        jl = 0.0 if (tel['left_grasping'] or np.linalg.norm(tip_l - grasp_pt) < 0.0045) else 1.0
    elif phase < 10:
        tl_tgt, jl = hold_pt, 0.0
    elif phase == 10:
        tl_tgt = bag['interior_pos'] + (tip_l - app_com) if tel['left_grasping'] else grasp_pt
        jl = 0.0 if (tel['left_grasping'] or np.linalg.norm(tip_l - grasp_pt) < 0.0055) else 1.0
    else:
        tl_tgt, jl = bag['mouth_pos'] + np.array([-0.016, -0.012, -0.010]), 1.0

    # right arm

    tr_tgt, jr = tip_r.copy(), 1.0
    if phase == 0:
        tr_tgt = np.array([-0.004, -0.016, 0.015]) + env._anatomy_offset
    elif phase in (1, 5):
        fibs = sim.fibers()
        mask = fibs['intact'] & (fibs['kind'] == (0 if phase == 1 else 1))
        if np.any(mask):
            mids = fibs['ab'][mask].mean(axis = 1)
            tr_tgt = mids[int(np.argmin(mids[:, 0]))]
            jr = 0.0 if np.linalg.norm(tip_r - tr_tgt) < (0.0065 if phase == 1 else 0.018) else 1.0
    elif phase in (2, 3, 4, 6, 7, 8, 9):
        pts = sim.vessel_state(2 if phase <= 4 else 1)['pos']
        if phase == 4:
            tgt = 0.5 * (pts[8] + pts[9])
        elif phase == 9:
            tgt = 0.5 * (pts[9] + pts[10])
        else:
            tgt = pts[{2: 5, 3: 11, 6: 4, 7: 7, 8: 12}[phase]]
        if float(np.linalg.norm(tip_r - tgt)) > 0.0040:
            needs_clear = abs(tip_r[0] - tgt[0]) > 0.0045 and tip_r[1] > tgt[1] - 0.005
            tr_tgt = np.array([tgt[0], tgt[1] - 0.008, tgt[2] - 0.002]) if needs_clear else tgt
            jr = 1.0
        else:
            tr_tgt, jr = tgt, 0.0
    elif phase == 10:
        tr_tgt, jr = bag['tab_pos'] + np.array([-0.006, -0.010, -0.006]), 1.0
    else:
        tab = bag['tab_pos']
        if not tel['right_grasping_bag']:
            tr_tgt, jr = tab, 0.0 if np.linalg.norm(tip_r - tab) < 0.005 else 1.0
        elif not tel['bag_closed']:
            tr_tgt, jr = tab, 0.0
        else:
            tr_tgt, jr = tab + np.array([0.008, -0.003, 0.014]), 0.0

    max_step = env.pos_step_scale * speed_frac

    def clamp_step(cur, des):
        d = des - cur
        dn = np.linalg.norm(d)
        return cur + d * (max_step / dn) if dn > max_step else des

    return env.compute_relative_action(
        (clamp_step(env._inst_pos[0], tl_tgt - l_off), q_l, jl),
        (clamp_step(env._inst_pos[1], tr_tgt - r_off), q_r, jr),
    ), phase

def collect_append_demo(
    env: AppendectomyEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0025,
    render_fn: Callable[[AppendSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> AppendDemo:
    env = default(env, AppendectomyEnv(randomize_scale = randomize_scale, max_steps = 440))
    obs, last_info = env.reset(seed = seed)
    sim = env.sim

    states, tactiles, actions, phase_ids, phases, right_tools, frames = [], [], [], [], [], [], []
    is_success = False

    for step_idx in range(env.max_steps):
        act, phase_id = append_expert_action(env)
        tool = PHASE_TO_RIGHT_TOOL[phase_id]
        phase_str = APPEND_PHASES[phase_id]

        states.append(obs['joint_state'].copy())
        tactiles.append(obs['tactile'].copy())
        actions.append(act.copy())
        phase_ids.append(phase_id)
        phases.append(phase_str)
        right_tools.append(tool)

        obs, _, term, trunc, last_info = env.step(act, right_tool = tool)
        if exists(render_fn) and (step_idx % render_stride == 0):
            tel = last_info['telemetry']
            frames.append(render_fn(sim, [
                f'Appendectomy Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                f'Phase {phase_id}: {phase_str}',
                f'Win:{tel["window_fibers_intact"]}/{tel["window_fibers_total"]} | Coag P/D:{int(tel["artery_prox_sealed"])}/{int(tel["artery_dist_sealed"])} | Loops:{tel["base_loops"]}/3 | Leaf:{tel["leaf_fibers_intact"]}/{tel["leaf_fibers_total"]}',
                f'Blood:{tel["blood_loss_ml"]:.2f}mL | Ent:{tel["enteric_leak_ml"]:.2f}mL | Bag:{int(100 * tel["app_in_bag_frac"])}% Cinch:{int(100 * tel["bag_closure"])}%',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel_final = last_info['telemetry']
    if exists(render_fn):
        frames.append(render_fn(sim, [
            f'{"APPENDECTOMY COMPLETE (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={len(actions)}',
            f'Artery Clean:{tel_final["artery_cleanly_divided"]} | Base Clean:{tel_final["base_cleanly_divided"]} ({tel_final["base_loops"]} loops) | Bag:{tel_final["bag_closed"]}',
            f'Blood:{tel_final["blood_loss_ml"]:.2f}mL | Ent:{tel_final["enteric_leak_ml"]:.2f}mL | Ext:{tel_final["bag_extraction_mm"]:.1f}mm',
        ]))

    return AppendDemo(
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

# safety & hemostasis demos

def _setup_elevated_env(seed: int = 0, max_steps: int = 220):
    env = AppendectomyEnv(randomize_scale = 0.0, max_steps = max_steps)
    env.reset(seed = seed)
    sim = env.sim
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    l_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.013]))
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))

    def move(pl, jl, pr, jr, n, tool = TOOL_SCISSORS):
        p0, r0 = env._inst_pos[0].copy(), env._inst_pos[1].copy()
        for k in range(1, n + 1):
            a = k / n
            act = env.compute_relative_action((p0 * (1 - a) + pl * a, q_l, jl), (r0 * (1 - a) + pr * a, q_r, jr))
            env.step(act, right_tool = tool)

    app_com, app_tip, _ = sim.appendix_pose()
    grasp_pt = 0.55 * app_com + 0.45 * app_tip
    p_l = grasp_pt - l_off
    p_l_ret = (grasp_pt + np.array([0.002, -0.004, 0.006])) - l_off

    move(p_l, 1.0, env._inst_pos[1].copy(), 1.0, 10, TOOL_DISSECTOR)
    move(p_l, 0.0, env._inst_pos[1].copy(), 1.0, 4, TOOL_DISSECTOR)
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 10, TOOL_DISSECTOR)
    return env, sim, p_l_ret, r_off, move

def run_unsafe_append_demo(*, cut_artery: bool = True, cut_base: bool = True, seed: int = 0) -> tuple[AppendSim, dict]:
    env, sim, p_l_ret, r_off, move = _setup_elevated_env(seed = seed, max_steps = 180)
    for active, vid in ((cut_artery, 2), (cut_base, 1)):
        if not active:
            continue
        pts = sim.vessel_state(vid)['pos']
        cut_pt = 0.5 * (pts[8] + pts[9]) - r_off
        move(p_l_ret, 0.0, cut_pt, 1.0, 10, TOOL_SCISSORS)
        move(p_l_ret, 0.0, cut_pt, 0.0, 5, TOOL_SCISSORS)
        move(p_l_ret, 0.0, cut_pt + np.array([0.0, -0.010, -0.004]), 1.0, 6, TOOL_SCISSORS)
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 36, TOOL_SCISSORS)
    return sim, sim.telemetry()

def run_hemostasis_demo(seed: int = 0) -> tuple[AppendSim, float, float]:
    env, sim, p_l_ret, r_off, move = _setup_elevated_env(seed = seed, max_steps = 220)
    pts = sim.vessel_state(2)['pos']
    cut_pt = 0.5 * (pts[8] + pts[9]) - r_off
    move(p_l_ret, 0.0, cut_pt, 1.0, 10, TOOL_SCISSORS)
    move(p_l_ret, 0.0, cut_pt, 0.0, 6, TOOL_SCISSORS)
    move(p_l_ret, 0.0, cut_pt + np.array([0.0, -0.010, 0.0]), 1.0, 20, TOOL_SCISSORS)
    bleed_before = sim.telemetry()['blood_loss_ml']

    for idx in (7, 10):
        stump = sim.vessel_state(2)['pos'][idx] - r_off
        move(p_l_ret, 0.0, stump, 1.0, 8, TOOL_CAUTERY)
        for _ in range(12):
            live_stump = sim.vessel_state(2)['pos'][idx] - r_off
            move(p_l_ret, 0.0, live_stump, 0.0, 1, TOOL_CAUTERY)
        move(p_l_ret, 0.0, live_stump + np.array([0.0, -0.008, 0.0]), 1.0, 4, TOOL_CAUTERY)

    bleed_after_seal = sim.telemetry()['blood_loss_ml']
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 25, TOOL_CAUTERY)
    return sim, bleed_before, sim.telemetry()['blood_loss_ml'] - bleed_after_seal
