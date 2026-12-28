from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from SRT_H.envs.appendectomy.engine import AppendSim, TOOL_CAUTERY, TOOL_DISSECTOR, TOOL_NAMES, TOOL_SCISSORS, TOOL_SUCTION_IRRIGATOR
from SRT_H.envs.appendectomy.env import APPEND_CORRECTIVE_COMMANDS, APPEND_PHASES, AppendectomyEnv, CORRECTIVE_TO_RIGHT_TOOL, PHASE_TO_RIGHT_TOOL
from SRT_H.envs.common import jaw_approach_target, quat_nlerp, quat_rotate, vessel_jaw_quat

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
    images: np.ndarray | None = None
    is_corrective: np.ndarray | None = None
    corrective_ids: np.ndarray | None = None

# phase & expert controller

def live_append_phase(
    tel: dict,
    *,
    min_retraction_mm: float = 1.8,
    max_window_fibers_intact: int = 1,
    target_base_loops: int = 3,
) -> int:
    if tel['base_cut']:
        return 10 if not tel['appendix_in_bag'] else 11
    if not tel['left_grasping'] or (tel['window_fibers_intact'] == tel['window_fibers_total'] and tel['app_retraction_mm'] < min_retraction_mm):
        return 0
    if tel['window_fibers_intact'] > max_window_fibers_intact:
        return 1
    if not tel['artery_prox_sealed']:
        return 2
    if not tel['artery_dist_sealed']:
        return 3
    if not tel['artery_cut']:
        return 4
    if tel['leaf_fibers_intact'] > 0:
        return 5
    if tel['base_loops'] < target_base_loops:
        return 6 + tel['base_loops']
    return 9

def live_append_corrective(tel: dict, *, cur_right_tool: int = -1) -> int | None:
    """Returns active corrective recovery command index (`APPEND_CORRECTIVE_COMMANDS`), or `None` if clean."""
    washing = cur_right_tool == TOOL_SUCTION_IRRIGATOR and tel.get('lens_splatter', 0.0) > 0.02
    if tel.get('lens_splatter', 0.0) >= 0.18 or washing:
        return 2
    pool_ml = tel.get('blood_pool_ml', 0.0) + tel.get('enteric_pool_ml', 0.0)
    suctioning = cur_right_tool == TOOL_SUCTION_IRRIGATOR
    pool_hi = 0.70 if suctioning else 2.6
    if pool_ml > pool_hi:
        return 0
    if tel.get('active_bleeders', 0) > 0:
        return 1
    if pool_ml > 0.50 or tel.get('pool_vol_ml', 0.0) > 0.85:
        return 0
    return None

def append_expert_step(
    env: AppendectomyEnv,
    *,
    speed_frac: float = 0.42,
    bite_depth_left: float = 0.0085,
    bite_depth_right: float = 0.0080,
    bite_depth_cautery: float = 0.0085,
    bite_depth_scissors: float = 0.0110,
    grasp_tip_mix: float = 0.45,
    hold_offset: tuple[float, float, float] = (0.036, -0.004, 0.041),
    counter_traction_offset: tuple[float, float, float] = (0.002, -0.005, 0.004),
    withdraw_offset: tuple[float, float, float] = (0.022, -0.018, -0.018),
    park_offset: tuple[float, float, float] = (-0.004, -0.016, 0.015),
    bag_approach_offset: tuple[float, float, float] = (-0.010, -0.014, -0.008),
    bag_extract_offset: tuple[float, float, float] = (0.008, -0.003, 0.014),
    grasp_dist_thresh: float = 0.0052,
    regrasp_dist_thresh: float = 0.0045,
    dissect_dist_thresh: float = 0.0055,
    leaf_clearance_x: float = 0.0025,
    leaf_stage_offset: tuple[float, float, float] = (0.005, -0.007, -0.003),
    leaf_cut_dist_thresh: float = 0.0060,
    bag_grasp_dist_thresh: float = 0.0045,
    jaw_spread_thresh: float = 0.5,
    jaw_grasp_thresh: float = 0.45,
    quat_interp_alpha: float = 0.5,
) -> tuple[np.ndarray, int, int | None, int]:
    sim = env.sim
    tel = sim.telemetry()
    phase = live_append_phase(tel)
    corr_id = live_append_corrective(tel, cur_right_tool = env._right_tool)
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    l_bite_off = quat_rotate(q_l, np.array([0.0, 0.0, bite_depth_left]))
    r_bite_off = quat_rotate(q_r, np.array([0.0, 0.0, bite_depth_right]))
    bite_l = env._inst_pos[0] + l_bite_off
    bite_r = env._inst_pos[1] + r_bite_off

    app_com, app_tip, _ = sim.appendix_pose()
    grasp_pt = (1.0 - grasp_tip_mix) * app_com + grasp_tip_mix * app_tip
    variant = tel.get('anatomy_variant', 'classic')
    if variant == 'retrocecal':
        hold_pt = env._app_grasp_rest + np.array([0.009, -0.010, 0.004], dtype = np.float64)
        ct_off = np.array([0.003, -0.004, 0.003], dtype = np.float64)
    elif variant == 'pelvic':
        hold_pt = env._app_grasp_rest + np.array([0.011, -0.011, -0.002], dtype = np.float64)
        ct_off = np.array([0.004, -0.005, 0.001], dtype = np.float64)
    else:
        hold_pt = np.asarray(hold_offset, dtype = np.float64) + env._anatomy_offset
        ct_off = np.asarray(counter_traction_offset, dtype = np.float64)
    bag = sim.endobag_state()

    max_step = env.pos_step_scale * (max(speed_frac, 0.65) if corr_id is not None else speed_frac)

    def clamp_step(cur, des):
        d = des - cur
        dn = np.linalg.norm(d)
        return cur + d * (max_step / dn) if dn > max_step else des

    # left arm
    if phase == 0:
        tl_tgt = grasp_pt if not tel['left_grasping'] else hold_pt
        jl = 0.0 if (tel['left_grasping'] or np.linalg.norm(bite_l - grasp_pt) < grasp_dist_thresh) else 1.0
    elif phase < 5:
        tl_tgt, jl = hold_pt, 0.0
    elif phase < 10:
        tl_tgt, jl = hold_pt + ct_off, 0.0
    elif phase == 10:
        tl_tgt = bag['interior_pos'] + (bite_l - app_com) if tel['left_grasping'] else grasp_pt
        jl = 0.0 if (tel['left_grasping'] or np.linalg.norm(bite_l - grasp_pt) < regrasp_dist_thresh) else 1.0
    else:
        tl_tgt, jl = bag['mouth_pos'] + np.asarray(withdraw_offset, dtype = np.float64), 1.0

    # Corrective emergency recovery (lens wash, suction-irrigation lavage, bipolar RF hemostasis)
    if corr_id is not None:
        fl = sim.fluid_state()
        r_tool = CORRECTIVE_TO_RIGHT_TOOL[corr_id]
        r_tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
        tip_r = env._inst_pos[1] + r_tip_off
        q_r_des = q_r.copy()
        if corr_id == 2:
            wash_tgt = np.array([0.006, -0.024, 0.036]) + env._anatomy_offset
            jr = 1.0 if float(np.linalg.norm(tip_r - wash_tgt)) < 0.012 else 0.52
            r_clevis_tgt = wash_tgt - r_tip_off
        elif corr_id == 0:
            pool_tgt = (fl['pool_pos'] + np.array([0.0, 0.0, -0.0020])) if fl['has_pool'] else (np.array([0.002, -0.005, 0.010]) + env._anatomy_offset)
            dist = float(np.linalg.norm(tip_r - pool_tgt))
            if dist > 0.012:
                jr = 0.52
            elif tel['blood_pool_ml'] > 2.6 and tel['irrigated_saline_ml'] < 0.9:
                jr = 1.0
            else:
                jr = 0.0
            r_clevis_tgt = pool_tgt - r_tip_off
        else:
            if fl['bleeder_vessel_id'] == 2:
                vs = sim.vessel_state(2)
                pts = vs['pos']
                cut_idx = np.where(vs['seg_cut'])[0]
                ci = int(cut_idx[0]) if len(cut_idx) > 0 else 8
                node_i = max(2, ci - 1) if vs['coag'][max(2, ci - 1)] < 0.85 else min(len(pts) - 2, ci + 2)
                q_r_des = vessel_jaw_quat(pts, node_i)
                tr_tgt, jr, r_bite_al = jaw_approach_target(env._inst_pos[1], q_r, pts[node_i], q_r_des, bite_depth = bite_depth_cautery)
                r_clevis_tgt = tr_tgt - r_bite_al
            else:
                bl_tgt = fl['bleeder_pos'] + np.array([0.0, -0.0020, 0.0])
                dist = float(np.linalg.norm(tip_r - bl_tgt))
                jr = 0.0 if dist < 0.0065 else 1.0
                r_clevis_tgt = bl_tgt - r_tip_off
        act = env.compute_relative_action(
            (clamp_step(env._inst_pos[0], tl_tgt - l_bite_off), q_l, jl),
            (clamp_step(env._inst_pos[1], r_clevis_tgt), quat_nlerp(q_r, q_r_des, quat_interp_alpha), jr),
        )
        return act, phase, corr_id, r_tool

    # right arm

    tr_tgt, jr, q_r_des = bite_r.copy(), 1.0, q_r.copy()
    if phase == 0:
        tr_tgt = np.asarray(park_offset, dtype = np.float64) + env._anatomy_offset
    elif phase in (1, 5):
        fibs = sim.fibers()
        mask = fibs['intact'] & (fibs['kind'] == (0 if phase == 1 else 1))
        if np.any(mask):
            mids = fibs['ab'][mask].mean(axis = 1)
            tr_tgt = mids[int(np.argmin(mids[:, 0]))]
            if phase == 1:
                # maryland blunt dissection: insert closed, spread open (0 -> 1) across fascia (Markovian)
                near = np.linalg.norm(bite_r - tr_tgt) < dissect_dist_thresh
                jr = 1.0 if (near and env._inst_jaw[1] < jaw_spread_thresh) else 0.0
            else:
                # scissor tips for mesoappendix leaf fibers; clear intact base safely before closing onto leaf
                r_bite_off = quat_rotate(q_r, np.array([0.0, 0.0, bite_depth_scissors]))
                tip_r = env._inst_pos[1] + r_bite_off
                base_pts = sim.vessel_state(1)['pos']
                base_end = base_pts[-1]
                if variant != 'classic':
                    # divide distal-most leaf fibers first so blades stay well clear of un-looped appendiceal base
                    tr_tgt = mids[int(np.argmax(np.linalg.norm(mids - base_end[None, :], axis = 1)))]
                min_base_dist = float(np.min(np.linalg.norm(base_pts - tip_r[None, :], axis = 1)))
                need_stage = (tip_r[0] < float(base_end[0]) + leaf_clearance_x) or (variant != 'classic' and min_base_dist < 0.0058)
                if need_stage:
                    sx, sy, sz = leaf_stage_offset
                    tr_tgt = np.array([max(tr_tgt[0], float(base_end[0]) + sx), tr_tgt[1] + sy, tr_tgt[2] + sz])
                    jr = 1.0
                else:
                    jr = 0.0 if float(np.linalg.norm(tip_r - tr_tgt)) < leaf_cut_dist_thresh else 1.0
    elif phase in (2, 3, 4, 6, 7, 8, 9):
        vid = 2 if phase <= 4 else 1
        vs = sim.vessel_state(vid)
        pts = vs['pos']
        if variant == 'retrocecal' and vid == 1:
            node_map = {6: 6, 7: 9, 8: 13}
            cut_i = 11
        elif variant == 'pelvic' and vid == 1:
            node_map = {6: 4, 7: 7, 8: 13}
            cut_i = 9
        else:
            node_map = {2: 6, 3: 11, 6: 4, 7: 7, 8: 12}
            cut_i = 8 if phase == 4 else 9
        if phase == 9 and variant != 'classic':
            looped_idx = np.where(vs['looped'])[0]
            if len(looped_idx) >= 3:
                mid_f = 0.5 * (int(looped_idx[1]) + int(looped_idx[2]))
                cut_i = int(mid_f)
                frac = mid_f - cut_i
                tgt = pts[cut_i] * (1.0 - frac) + pts[cut_i + 1] * frac
            else:
                tgt = 0.5 * (pts[cut_i] + pts[cut_i + 1])
            node_i = cut_i
        else:
            node_i = cut_i if phase in (4, 9) else node_map[phase]
            tgt = 0.5 * (pts[cut_i] + pts[cut_i + 1]) if phase in (4, 9) else pts[node_i]
        q_r_des = vessel_jaw_quat(pts, node_i)
        bite_depth = bite_depth_cautery if phase in (2, 3) else bite_depth_right
        tr_tgt, jr, r_bite_off = jaw_approach_target(env._inst_pos[1], q_r, tgt, q_r_des, bite_depth = bite_depth)
        if variant != 'classic':
            d1_now = sim.instrument_state(1)
            e_fwd = quat_rotate(q_r_des, np.array([0.0, 0.0, 1.0]))
            need_open = d1_now['tool_mode'] != PHASE_TO_RIGHT_TOOL[phase]
            if not need_open and phase == 9 and jr < 0.5:
                # ensure scissors are tightly centered between loops 2 & 3 (within 1.6 mm along vessel) before shearing
                e_open = quat_rotate(q_r_des, np.array([0.0, 1.0, 0.0]))
                e_hinge = np.cross(e_open, e_fwd)
                x_err = abs(float(np.dot(tgt - env._inst_pos[1], e_hinge)))
                need_open = x_err > 0.0016
            if not need_open and phase in (6, 7, 8) and jr < 0.5 and d1_now['jaw'] < 0.45:
                lp_pos = sim.loops()['pos']
                need_open = len(lp_pos) > 0 and float(np.min(np.linalg.norm(lp_pos - bite_r[None, :], axis = 1))) < 0.0030
            if need_open:
                tr_tgt, jr = tgt - e_fwd * 0.011, 1.0
    elif phase == 10:
        tr_tgt, jr = bag['tab_pos'] + np.asarray(bag_approach_offset, dtype = np.float64), 1.0
    else:
        tab = bag['tab_pos']
        if not tel['right_grasping_bag']:
            tr_tgt, jr = tab, 0.0 if (np.linalg.norm(bite_r - tab) < bag_grasp_dist_thresh and env._inst_jaw[1] > jaw_grasp_thresh) else 1.0
        elif not tel['bag_closed']:
            tr_tgt, jr = tab, 0.0
        else:
            tr_tgt, jr = tab + np.asarray(bag_extract_offset, dtype = np.float64), 0.0

    act = env.compute_relative_action(
        (clamp_step(env._inst_pos[0], tl_tgt - l_bite_off), q_l, jl),
        (clamp_step(env._inst_pos[1], tr_tgt - r_bite_off), quat_nlerp(q_r, q_r_des, quat_interp_alpha), jr),
    )
    return act, phase, None, PHASE_TO_RIGHT_TOOL[phase]


def append_expert_action(env: AppendectomyEnv, **kwargs) -> tuple[np.ndarray, int]:
    act, phase, _corr, _tool = append_expert_step(env, **kwargs)
    return act, phase


def collect_append_hemorrhage_recovery_demo(
    env: AppendectomyEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0020,
    trigger_step: int = 70,
    rate_ml_s: float = 2.6,
    initial_pool_ml: float = 4.6,
    splatter: float = 0.65,
    max_steps: int = 640,
    render_fn: Callable[[AppendSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> AppendDemo:
    """Closed-loop appendectomy demo with mid-procedure mesoappendix hemorrhage, lens splatter,
    saline wash, suction-irrigation lavage, bipolar RF hemostasis, and full bagged extraction."""
    if env is None:
        env = AppendectomyEnv(
            randomize_scale = randomize_scale,
            max_steps = max_steps,
            complication_config = dict(
                kind = 'meso_bleed',
                trigger_step = trigger_step,
                rate_ml_s = rate_ml_s,
                initial_pool_ml = initial_pool_ml,
                splatter = splatter,
            ),
        )
    obs, last_info = env.reset(seed = seed)
    sim = env.sim
    variant_tag = env._episode_anatomy_variant

    states, tactiles, actions, phase_ids, phases, right_tools = [], [], [], [], [], []
    is_corr_list, corr_id_list, frames, images = [], [], [], []
    is_success = False
    cur_tool = int(env._right_tool)
    prev_is_c = 0
    exchange_rem = 0

    for step_idx in range(max_steps):
        act, phase, corr_id, desired_tool = append_expert_step(env)
        is_c = 1 if corr_id is not None else 0
        c_lbl = int(corr_id) if corr_id is not None else 0
        cmd_str = APPEND_CORRECTIVE_COMMANDS[c_lbl] if is_c else APPEND_PHASES[phase]

        if is_c and not prev_is_c and desired_tool != cur_tool:
            exchange_rem = 6
        if is_c and exchange_rem > 0:
            exchange_rem -= 1
            tool = cur_tool
        else:
            cur_tool = desired_tool
            exchange_rem = 0
            tool = cur_tool
        prev_is_c = is_c

        states.append(obs['joint_state'].copy())
        tactiles.append(obs['tactile'].copy())
        if 'images' in obs:
            images.append(obs['images'].copy())
        actions.append(act.copy())
        phase_ids.append(phase)
        phases.append(cmd_str)
        right_tools.append(tool)
        is_corr_list.append(is_c)
        corr_id_list.append(c_lbl)

        obs, _, term, trunc, last_info = env.step(act, right_tool = tool)
        if exists(render_fn) and (step_idx % render_stride == 0):
            tel = last_info['telemetry']
            tag = f'CORRECTIVE[{c_lbl}]' if is_c else f'Phase {phase}'
            frames.append(render_fn(sim, [
                f'Append Hemorrhage Recovery [{variant_tag}] Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                f'{tag}: {cmd_str}',
                f'Pool:{tel["blood_pool_ml"]:.2f}mL B / {tel["saline_pool_ml"]:.2f}mL S | Bleeders:{tel["active_bleeders"]} | Hemo:{tel["hemostasis_count"]} | Splatter:{tel["lens_splatter"]:.2f}',
                f'Loops:{tel["base_loops"]}/3 | Bag:{int(100 * tel["app_in_bag_frac"])}% | Ext:{tel["bag_extraction_mm"]:.1f}mm',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel_final = last_info['telemetry']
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
        images = np.asarray(images, dtype = np.uint8) if images else None,
        is_corrective = np.asarray(is_corr_list, dtype = np.int64),
        corrective_ids = np.asarray(corr_id_list, dtype = np.int64),
    )

def collect_append_demo(
    env: AppendectomyEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0025,
    anatomy_variant: str = 'classic',
    speed_frac: float = 0.42,
    render_fn: Callable[[AppendSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> AppendDemo:
    env = default(env, AppendectomyEnv(randomize_scale = randomize_scale, anatomy_variant = anatomy_variant, max_steps = 480))
    obs, last_info = env.reset(seed = seed)
    sim = env.sim
    variant_tag = env._episode_anatomy_variant

    states, tactiles, actions, phase_ids, phases, right_tools, frames, images = [], [], [], [], [], [], [], []
    is_success = False

    for step_idx in range(env.max_steps):
        act, phase_id = append_expert_action(env, speed_frac = speed_frac)
        tool = PHASE_TO_RIGHT_TOOL[phase_id]
        phase_str = APPEND_PHASES[phase_id]

        states.append(obs['joint_state'].copy())
        tactiles.append(obs['tactile'].copy())
        if 'images' in obs:
            images.append(obs['images'].copy())
        actions.append(act.copy())
        phase_ids.append(phase_id)
        phases.append(phase_str)
        right_tools.append(tool)

        obs, _, term, trunc, last_info = env.step(act, right_tool = tool)
        if exists(render_fn) and (step_idx % render_stride == 0):
            tel = last_info['telemetry']
            frames.append(render_fn(sim, [
                f'Appendectomy [{variant_tag}] Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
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
        images = np.asarray(images, dtype = np.uint8) if images else None,
    )

# safety & hemostasis demos

def _setup_elevated_env(seed: int = 0, max_steps: int = 240):
    env = AppendectomyEnv(randomize_scale = 0.0, max_steps = max_steps)
    env.reset(seed = seed)
    sim = env.sim
    q_l = env._inst_quat[0].copy()
    l_bite_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.0085]))

    def move(pl, jl, pr, jr, n, tool = TOOL_SCISSORS, qr = None):
        p0, r0 = env._inst_pos[0].copy(), env._inst_pos[1].copy()
        qr0 = env._inst_quat[1].copy()
        qr1 = qr0 if qr is None else qr
        for k in range(1, n + 1):
            a = k / n
            act = env.compute_relative_action((p0 * (1 - a) + pl * a, q_l, jl), (r0 * (1 - a) + pr * a, quat_nlerp(qr0, qr1, a), jr))
            env.step(act, right_tool = tool)

    app_com, app_tip, _ = sim.appendix_pose()
    grasp_pt = 0.55 * app_com + 0.45 * app_tip
    p_l = grasp_pt - l_bite_off
    p_l_ret = (grasp_pt + np.array([0.002, -0.004, 0.006])) - l_bite_off

    move(p_l, 1.0, env._inst_pos[1].copy(), 1.0, 10, TOOL_DISSECTOR)
    move(p_l, 0.0, env._inst_pos[1].copy(), 1.0, 5, TOOL_DISSECTOR)
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 10, TOOL_DISSECTOR)
    return env, sim, p_l_ret, move

def _cut_vessel_mid(sim: AppendSim, p_l_ret: np.ndarray, move, vid: int, close_steps: int, retract_steps: int):
    pts = sim.vessel_state(vid)['pos']
    q_al = vessel_jaw_quat(pts, 8)
    fwd = quat_rotate(q_al, np.array([0.0, 0.0, 1.0]))
    r_off = fwd * 0.0080
    cut_pt = 0.5 * (pts[8] + pts[9])
    move(p_l_ret, 0.0, (cut_pt - fwd * 0.009) - r_off, 1.0, 8, TOOL_SCISSORS, qr = q_al)
    move(p_l_ret, 0.0, cut_pt - r_off, 1.0, 6, TOOL_SCISSORS, qr = q_al)
    move(p_l_ret, 0.0, cut_pt - r_off, 0.0, close_steps, TOOL_SCISSORS, qr = q_al)
    move(p_l_ret, 0.0, (cut_pt - fwd * 0.010) - r_off, 1.0, retract_steps, TOOL_SCISSORS, qr = q_al)

def run_unsafe_append_demo(*, cut_artery: bool = True, cut_base: bool = True, seed: int = 0) -> tuple[AppendSim, dict]:
    env, sim, p_l_ret, move = _setup_elevated_env(seed = seed, max_steps = 200)
    for active, vid in ((cut_artery, 2), (cut_base, 1)):
        if active:
            _cut_vessel_mid(sim, p_l_ret, move, vid, close_steps = 5, retract_steps = 6)
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 36, TOOL_SCISSORS)
    return sim, sim.telemetry()

def run_hemostasis_demo(seed: int = 0) -> tuple[AppendSim, float, float]:
    env, sim, p_l_ret, move = _setup_elevated_env(seed = seed, max_steps = 260)
    _cut_vessel_mid(sim, p_l_ret, move, 2, close_steps = 6, retract_steps = 20)
    bleed_before = sim.telemetry()['blood_loss_ml']

    for idx in (7, 10):
        pts = sim.vessel_state(2)['pos']
        q_st = vessel_jaw_quat(pts, idx)
        fwd_st = quat_rotate(q_st, np.array([0.0, 0.0, 1.0]))
        r_st = fwd_st * 0.0080
        stump = pts[idx]
        move(p_l_ret, 0.0, (stump - fwd_st * 0.009) - r_st, 1.0, 7, TOOL_CAUTERY, qr = q_st)
        move(p_l_ret, 0.0, stump - r_st, 1.0, 5, TOOL_CAUTERY, qr = q_st)
        for _ in range(12):
            live_stump = sim.vessel_state(2)['pos'][idx] - r_st
            move(p_l_ret, 0.0, live_stump, 0.0, 1, TOOL_CAUTERY, qr = q_st)
        move(p_l_ret, 0.0, (sim.vessel_state(2)['pos'][idx] - fwd_st * 0.009) - r_st, 1.0, 5, TOOL_CAUTERY, qr = q_st)

    bleed_after_seal = sim.telemetry()['blood_loss_ml']
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), 1.0, 25, TOOL_CAUTERY)
    return sim, bleed_before, sim.telemetry()['blood_loss_ml'] - bleed_after_seal
