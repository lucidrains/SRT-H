"""Closed-loop 12-phase cholecystectomy teacher, reactive DAgger expert, and unsafe-cut demo."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from SRT_H.envs.cholecystectomy.engine import (
    CholeSim,
    TOOL_NAMES,
    TOOL_SCISSORS,
    TOOL_SUCTION_IRRIGATOR,
)
from SRT_H.envs.cholecystectomy.env import (
    CHOLE_CORRECTIVE_COMMANDS,
    CHOLE_PHASES,
    CORRECTIVE_TO_RIGHT_TOOL,
    CholecystectomyEnv,
    PHASE_TO_RIGHT_TOOL,
)
from SRT_H.envs.common import jaw_approach_target, quat_nlerp, quat_rotate, vessel_jaw_quat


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
    images: np.ndarray | None = None
    is_corrective: np.ndarray | None = None
    corrective_ids: np.ndarray | None = None


def collect_chole_demo(
    env: CholecystectomyEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0025,
    anatomy_variant: str = 'classic',
    render_fn: Callable[[CholeSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> CholeDemo:
    env = env or CholecystectomyEnv(randomize_scale = randomize_scale, anatomy_variant = anatomy_variant, max_steps = 440)
    obs, last_info = env.reset(seed = seed)
    sim = env.sim
    variant_tag = env._episode_anatomy_variant

    q_l = env._inst_quat[0].copy()
    q_r_nom = env._inst_quat[1].copy()
    left_for_bite = lambda p: p - quat_rotate(q_l, np.array([0.0, 0.0, 0.0085]))
    right_for_bite = lambda p, q: p - quat_rotate(q, np.array([0.0, 0.0, 0.0080]))
    right_for_tip = lambda p, q: p - quat_rotate(q, np.array([0.0, 0.0, 0.0110]))

    states, tactiles, actions, phase_ids, phases, right_tools, frames, images = [], [], [], [], [], [], [], []
    done, is_success, step_idx = False, False, 0

    def step_to(p_l_tgt, j_l: float, p_r_tgt, j_r: float, phase_id: int, n_steps: int, q_r_tgt: np.ndarray | None = None):
        nonlocal obs, done, is_success, last_info, step_idx
        p_l0, p_r0 = env._inst_pos[0].copy(), env._inst_pos[1].copy()
        q_r0 = env._inst_quat[1].copy()
        q_r1 = q_r0 if q_r_tgt is None else q_r_tgt
        tool = PHASE_TO_RIGHT_TOOL[phase_id]
        env.set_right_tool(tool)
        phase_str = CHOLE_PHASES[phase_id]

        for k in range(1, n_steps + 1):
            if done:
                return
            a = k / n_steps
            q_rk = quat_nlerp(q_r0, q_r1, a)
            act = env.compute_relative_action((p_l0 * (1 - a) + p_l_tgt * a, q_l, j_l), (p_r0 * (1 - a) + p_r_tgt * a, q_rk, j_r))
            states.append(obs['joint_state'].copy())
            tactiles.append(obs['tactile'].copy())
            if 'images' in obs:
                images.append(obs['images'].copy())
            actions.append(act.copy())
            phase_ids.append(phase_id)
            phases.append(phase_str)
            right_tools.append(tool)

            obs, _rew, term, trunc, last_info = env.step(act, right_tool = tool)
            if render_fn is not None and (step_idx % render_stride == 0):
                tel = last_info['telemetry']
                frames.append(render_fn(sim, [
                    f'Cholecystectomy [{variant_tag}] Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                    f'Phase {phase_id}: {phase_str}',
                    f'Fascia: {tel["calot_fibers_intact"]}/{tel["calot_fibers_total"]} | Clips D/A: {tel["duct_clips"]}/{tel["artery_clips"]} | Bed: {tel["bed_fibers_intact"]}/{tel["bed_fibers_total"]}',
                    f'Blood: {tel["blood_loss_ml"]:.2f}mL | Bile: {tel["bile_leak_ml"]:.2f}mL | CBD: {tel["cbd_injured"]}',
                ]))
            step_idx += 1
            if term or trunc:
                done, is_success = True, bool(last_info['is_success'])
                return

    # phase 0: open-jaw bite & gentle retraction of gallbladder infundibulum
    gb_com, gb_neck = sim.gb_com_and_neck()
    grasp_pt = 0.55 * gb_neck + 0.45 * gb_com + np.array([0.0, -0.002, 0.0])
    p_r_park = env._inst_pos[1].copy()
    step_to(left_for_bite(grasp_pt), 1.0, p_r_park, 1.0, 0, 14, q_r_nom)
    step_to(left_for_bite(grasp_pt), 0.0, p_r_park, 1.0, 0, 5, q_r_nom)
    p_l_retract = left_for_bite(grasp_pt + np.array([0.0055, -0.0025, 0.0035]))
    step_to(p_l_retract, 0.0, p_r_park, 1.0, 0, 14, q_r_nom)

    # phase 1: blunt dissection of calot's triangle fascia via maryland jaw-spreading
    duct_pts, art_pts = sim.vessel_state(1)['pos'], sim.vessel_state(2)['pos']
    calot_l = 0.5 * (duct_pts[3] + art_pts[3])
    calot_m = 0.5 * (duct_pts[7] + art_pts[7])
    calot_r = 0.5 * (duct_pts[12] + art_pts[12])
    step_to(p_l_retract, 0.0, right_for_bite(calot_l + np.array([0.0, -0.007, 0.0]), q_r_nom), 0.0, 1, 8, q_r_nom)
    for pt, n_go in ((calot_l, 4), (calot_m, 5), (calot_r, 7)):
        step_to(p_l_retract, 0.0, right_for_bite(pt, q_r_nom), 0.0, 1, n_go, q_r_nom)
        step_to(p_l_retract, 0.0, right_for_bite(pt, q_r_nom), 1.0, 1, 4, q_r_nom)
    for _pass in range(2):
        fibs = sim.fibers()
        rem_calot = fibs['intact'] & (fibs['kind'] == 0)
        if not np.any(rem_calot):
            break
        for mid in fibs['ab'][rem_calot].mean(axis = 1):
            step_to(p_l_retract, 0.0, right_for_bite(mid, q_r_nom), 0.0, 1, 4, q_r_nom)
            step_to(p_l_retract, 0.0, right_for_bite(mid, q_r_nom), 1.0, 1, 3, q_r_nom)

    def approach_and_close(vid: int, node_i: int, pt_fn, ph_id: int, done_fn):
        pts = sim.vessel_state(vid)['pos']
        q_al = vessel_jaw_quat(pts, node_i)
        fwd = quat_rotate(q_al, np.array([0.0, 0.0, 1.0]))
        step_to(p_l_retract, 0.0, env._inst_pos[1] - fwd * 0.010, 1.0, ph_id, 6, q_al)
        for lead, n_trk in ((0.009, 8), (0.0, 6)):
            for rem in range(n_trk, 0, -1):
                if done:
                    return
                pts = sim.vessel_state(vid)['pos']
                q_al = vessel_jaw_quat(pts, node_i)
                fwd = quat_rotate(q_al, np.array([0.0, 0.0, 1.0]))
                des = right_for_bite(pt_fn(pts) - fwd * lead, q_al)
                step_to(p_l_retract, 0.0, env._inst_pos[1] + (des - env._inst_pos[1]) / rem, 1.0, ph_id, 1, q_al)
        for _ in range(7):
            if done or done_fn():
                break
            pts = sim.vessel_state(vid)['pos']
            q_al = vessel_jaw_quat(pts, node_i)
            step_to(p_l_retract, 0.0, right_for_bite(pt_fn(pts), q_al), 0.0, ph_id, 1, q_al)

    def clip_vessel(vid: int, ph_ids: tuple[int, int, int]):
        key = 'duct_clips' if vid == 1 else 'artery_clips'
        if variant_tag == 'caterpillar_artery' and vid == 2:
            nodes = (6, 9, 13)
        elif variant_tag == 'classic':
            nodes = (4, 7, 12)
        else:
            nodes = (5, 8, 12)
        for clip_num, (node_i, ph_id) in enumerate(zip(nodes, ph_ids), start = 1):
            if not done:
                approach_and_close(vid, node_i, lambda p, i = node_i: p[i], ph_id, lambda c = clip_num: last_info['telemetry'][key] >= c)

    def cut_vessel(vid: int, ph_id: int):
        key = 'duct_cut' if vid == 1 else 'artery_cut'
        if variant_tag == 'caterpillar_artery' and vid == 2:
            cut_i = 11
        elif variant_tag == 'classic':
            cut_i = 9
        else:
            cut_i = 10
        approach_and_close(vid, cut_i, lambda p, i = cut_i: 0.5 * (p[i] + p[i + 1]), ph_id, lambda: last_info['telemetry'][key])

    # phases 2..9: align wrist, straddle open jaws, clip & divide cystic duct then artery
    clip_vessel(1, (2, 3, 4))
    cut_vessel(1, 5)
    clip_vessel(2, (6, 7, 8))
    cut_vessel(2, 9)

    # phase 10: dissect liver-bed serosa under counter-traction using scissor tips
    p_l_bed = left_for_bite(grasp_pt + np.array([0.0075, -0.0085, 0.0065]))
    step_to(p_l_bed, 0.0, env._inst_pos[1] + np.array([0.0, -0.010, -0.004]), 1.0, 10, 8, q_r_nom)
    for _ in range(28):
        if done or last_info['telemetry']['bed_fibers_intact'] == 0:
            break
        fibs = sim.fibers()
        mask = fibs['intact'] & (fibs['kind'] == 1)
        if not np.any(mask):
            break
        mids = fibs['ab'][mask].mean(axis = 1)
        tgt_f = mids[int(np.argmin(mids[:, 0]))]
        step_to(p_l_bed, 0.0, right_for_tip(tgt_f + np.array([0.0, -0.002, 0.0]), q_r_nom), 0.0, 10, 3, q_r_nom)

    # phase 11: extract freed gallbladder (withdraw scissors clear first)
    p_l_ext = left_for_bite(grasp_pt + np.array([0.018, -0.011, 0.018]))
    p_r_clr = right_for_tip(np.array([-0.016, -0.020, 0.016]) + env._anatomy_offset, q_r_nom)
    step_to(p_l_bed, 0.0, p_r_clr, 1.0, 11, 6, q_r_nom)
    step_to(p_l_ext, 0.0, p_r_clr, 1.0, 11, 24, q_r_nom)
    step_to(p_l_ext, 0.0, p_r_clr, 1.0, 11, 6, q_r_nom)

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
        images = np.asarray(images, dtype = np.uint8) if images else None,
    )


def live_chole_phase(tel: dict) -> int:
    if (not tel['left_grasping']) or (tel['calot_fibers_intact'] == tel['calot_fibers_total'] and tel['gb_retraction_mm'] < 2.2):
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


def live_chole_corrective(tel: dict, fl: dict) -> int | None:
    """Determines whether an active intraoperative complication demands corrective recovery:
      3 = wash blood splatter from laparoscope lens
      0 = aspirate pooled blood/bile & irrigate surgical field
      1 = thermally coagulate active liver-bed parenchymal bleeder (62-105 C)
      2 = apply rescue clip to bleeding cystic vessel stump
    """
    if tel['lens_splatter'] >= 0.02:
        return 3
    suctioning = int(tel.get('right_tool', -1)) == TOOL_SUCTION_IRRIGATOR
    # Hysteresis: enter suction when deep pool (>= 2.8 mL) obscures field, and keep suctioning
    # down to < 0.75 mL before switching to hemostasis so active bleeders don't ping-pong tools!
    pool_hi = 0.75 if suctioning else 2.8
    bile_hi = 0.45 if suctioning else 1.5
    if tel['blood_pool_ml'] >= pool_hi or tel['bile_pool_ml'] >= bile_hi:
        return 0
    if fl['has_bleeder']:
        return 1 if fl['bleeder_vessel_id'] == 0 else 2
    if tel['blood_pool_ml'] >= 0.45 or tel['bile_pool_ml'] >= 0.30 or tel['saline_pool_ml'] >= 1.2:
        return 0
    return None


def chole_expert_step(env: CholecystectomyEnv) -> tuple[np.ndarray, int, int | None, int]:
    """Reactive closed-loop surgical supervisor with full intraoperative complication recovery.

    Returns `(action, nominal_phase_id, corrective_id_or_None, right_tool_id)`.
    """
    sim = env.sim
    tel = sim.telemetry()
    fl = sim.fluid_state()
    phase = live_chole_phase(tel)
    corr_id = live_chole_corrective(tel, fl)

    q_l = env._inst_quat[0].copy()
    q_r = env._inst_quat[1].copy()
    l_bite_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.0085]))
    r_bite_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.0080]))
    r_tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.0130]))
    bite_l = env._inst_pos[0] + l_bite_off
    bite_r = env._inst_pos[1] + r_bite_off
    tip_r = env._inst_pos[1] + r_tip_off

    gb_com, gb_neck = sim.gb_com_and_neck()
    grasp_pt = 0.55 * gb_neck + 0.45 * gb_com + np.array([0.0, -0.002, 0.0])
    base_neck = env._gb_grasp_rest.copy()

    if phase == 0:
        tl_tgt = grasp_pt if not tel['left_grasping'] else base_neck + np.array([0.0055, -0.0025, 0.0035])
        jl = 0.0 if (tel['left_grasping'] or np.linalg.norm(bite_l - grasp_pt) < 0.004) else 1.0
    elif phase < 10:
        tl_tgt, jl = base_neck + np.array([0.0055, -0.0025, 0.0035]), 0.0
    elif phase == 10:
        tl_tgt, jl = base_neck + np.array([0.0065, -0.0075, 0.0055]), 0.0
    else:
        tl_tgt, jl = base_neck + np.array([0.018, -0.011, 0.018]), 0.0

    def clamp_step(cur, des):
        d = des - cur
        dn = np.linalg.norm(d)
        return cur + d * (env.pos_step_scale / dn) if dn > env.pos_step_scale else des

    # Active complication recovery overrides nominal phase until hemostasis & field visibility are restored!
    if corr_id is not None:
        r_tool = CORRECTIVE_TO_RIGHT_TOOL[corr_id]
        q_r_nom = quat_rotate(np.array([0.0, 0.0, 0.0, 1.0]), np.array([0.0, 0.0, 1.0]))
        _ = q_r_nom
        q_r_des = q_r.copy()
        if corr_id == 3:
            # Retract suction-irrigator cannula toward laparoscope & flush sterile saline over optics
            wash_tip = np.array([-0.006, -0.018, 0.030]) + env._anatomy_offset
            dist = float(np.linalg.norm(tip_r - wash_tip))
            jr = 1.0 if dist < 0.012 else 0.52
            r_clevis_tgt = wash_tip - r_tip_off
        elif corr_id == 0:
            # Suction / brief saline lavage over deepest pooled pocket
            pool_tgt = (fl['pool_pos'] + np.array([0.0, 0.0, -0.0015])) if fl['has_pool'] else (np.array([-0.004, 0.003, 0.014]) + env._anatomy_offset)
            dist = float(np.linalg.norm(tip_r - pool_tgt))
            if dist > 0.011:
                jr = 0.52  # neutral trumpet valve during traverse
            elif tel['blood_pool_ml'] > 2.6 and tel['irrigated_saline_ml'] < 0.9:
                jr = 1.0   # brief saline lavage pulse to dilute crimson opacity & rinse tissue
            else:
                jr = 0.0   # full 18 mL/s aspiration
            r_clevis_tgt = pool_tgt - r_tip_off
        elif corr_id == 1:
            # Controlled soft-coag hemostasis (65-102 C) of liver-bed parenchymal bleeder without ablation!
            bl_tgt = fl['bleeder_pos'] + np.array([0.0, -0.0020, 0.0])
            dist = float(np.linalg.norm(tip_r - bl_tgt))
            jr = 0.22 if dist < 0.0065 else 1.0  # soft-coag pedal only when squarely on bleeder!
            r_clevis_tgt = bl_tgt - r_tip_off
        else:
            # Rescue clip onto leaking cystic vessel stump
            vid = fl['bleeder_vessel_id'] if fl['bleeder_vessel_id'] in (1, 2) else 2
            vs = sim.vessel_state(vid)
            pts = vs['pos']
            cut_indices = np.where(vs['seg_cut'])[0]
            cut_i = int(cut_indices[0]) if len(cut_indices) > 0 else 8
            # Pick nearest unclipped node on proximal or distal stump
            cand = [i for i in range(max(2, cut_i - 3), min(len(pts) - 2, cut_i + 4)) if not vs['clipped'][i]]
            node_i = cand[0] if cand else max(2, cut_i - 1)
            q_r_des = vessel_jaw_quat(pts, node_i)
            tr_tgt, jr, r_bite_off_al = jaw_approach_target(env._inst_pos[1], q_r, pts[node_i], q_r_des, bite_depth = 0.0080)
            r_clevis_tgt = tr_tgt - r_bite_off_al

        act = env.compute_relative_action(
            (clamp_step(env._inst_pos[0], tl_tgt - l_bite_off), q_l, jl),
            (clamp_step(env._inst_pos[1], r_clevis_tgt), quat_nlerp(q_r, q_r_des, 0.5), jr),
        )
        return act, phase, corr_id, r_tool

    tr_tgt, jr, q_r_des = bite_r.copy(), 1.0, q_r.copy()
    if phase == 0:
        tr_tgt = np.array([-0.012, -0.014, 0.015]) + env._anatomy_offset
    elif phase in (1, 10):
        fibs = sim.fibers()
        mask = fibs['intact'] & (fibs['kind'] == (0 if phase == 1 else 1))
        if np.any(mask):
            mids = fibs['ab'][mask].mean(axis = 1)
            tr_tgt = mids[int(np.argmin(mids[:, 0]))]
            if phase == 1:
                near = np.linalg.norm(bite_r - tr_tgt) < 0.0055
                jr = 1.0 if (near and env._inst_jaw[1] < 0.5) else 0.0
            else:
                jr = 0.0 if np.linalg.norm(bite_r - tr_tgt) < 0.008 else 1.0
    elif phase in (2, 3, 4, 5, 6, 7, 8, 9):
        vid = 1 if phase <= 5 else 2
        pts = sim.vessel_state(vid)['pos']
        var = tel.get('anatomy_variant', 'classic')
        if var == 'caterpillar_artery' and vid == 2:
            cut_i = 11
            clip_map = {6: 6, 7: 9, 8: 13}
        elif var == 'classic':
            cut_i = 9
            clip_map = {2: 4, 3: 7, 4: 12, 6: 4, 7: 7, 8: 12}
        else:
            cut_i = 10
            clip_map = {2: 5, 3: 8, 4: 12, 6: 5, 7: 8, 8: 12}
        node_i = cut_i if phase in (5, 9) else clip_map[phase]
        q_r_des = vessel_jaw_quat(pts, node_i)
        tgt = 0.5 * (pts[cut_i] + pts[cut_i + 1]) if phase in (5, 9) else pts[node_i]
        tr_tgt, jr, r_bite_off = jaw_approach_target(env._inst_pos[1], q_r, tgt, q_r_des, bite_depth = 0.0080)
        if var != 'classic' and sim.instrument_state(1)['tool_mode'] != PHASE_TO_RIGHT_TOOL[phase]:
            e_fwd = quat_rotate(q_r_des, np.array([0.0, 0.0, 1.0]))
            tr_tgt, jr = tgt - e_fwd * 0.011, 1.0
    else:
        tr_tgt = np.array([-0.014, -0.018, 0.016]) + env._anatomy_offset

    act = env.compute_relative_action(
        (clamp_step(env._inst_pos[0], tl_tgt - l_bite_off), q_l, jl),
        (clamp_step(env._inst_pos[1], tr_tgt - r_bite_off), quat_nlerp(q_r, q_r_des, 0.5), jr),
    )
    return act, phase, None, PHASE_TO_RIGHT_TOOL[phase]


def chole_expert_action(env: CholecystectomyEnv) -> tuple[np.ndarray, int]:
    """Reactive closed-loop surgical supervisor from any drifted state (for DAgger)."""
    act, phase, _corr, _tool = chole_expert_step(env)
    return act, phase


def collect_chole_hemorrhage_recovery_demo(
    env: CholecystectomyEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0020,
    trigger_step: int = 62,
    rate_ml_s: float = 2.6,
    initial_pool_ml: float = 4.6,
    splatter: float = 0.65,
    max_steps: int = 620,
    render_fn: Callable[[CholeSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> CholeDemo:
    """Closed-loop cholecystectomy demo with mid-procedure liver-bed hemorrhage, blood pooling,
    laparoscope splatter, saline lens-wash, suction-irrigation lavage, soft-coag thermal hemostasis,
    and full surgical completion (generating real `is_corrective` / `corrective_ids` labels for SRT-H)."""
    if env is None:
        env = CholecystectomyEnv(
            randomize_scale = randomize_scale,
            max_steps = max_steps,
            complication_config = dict(
                kind = 'liver_bed_bleed',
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
        act, phase, corr_id, desired_tool = chole_expert_step(env)
        is_c = 1 if corr_id is not None else 0
        c_lbl = int(corr_id) if corr_id is not None else 0
        cmd_str = CHOLE_CORRECTIVE_COMMANDS[c_lbl] if is_c else CHOLE_PHASES[phase]

        # Realistic onset reaction window (~6 frames) when first entering corrective recovery so
        # HLP learns onset detection from bleed/pool/splatter cues rather than a tool_oh shortcut!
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

        obs, _rew, term, trunc, last_info = env.step(act, right_tool = tool)
        if render_fn is not None and (step_idx % render_stride == 0):
            tel = last_info['telemetry']
            tag = f'CORRECTIVE[{c_lbl}]' if is_c else f'Phase {phase}'
            frames.append(render_fn(sim, [
                f'Hemorrhage Recovery [{variant_tag}] Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                f'{tag}: {cmd_str}',
                f'Pool:{tel["blood_pool_ml"]:.2f}mL B / {tel["saline_pool_ml"]:.2f}mL S | Bleeders:{tel["active_bleeders"]} | Hemostasis:{tel["hemostasis_count"]} | Splatter:{tel["lens_splatter"]:.2f}',
                f'Clips D/A:{tel["duct_clips"]}/{tel["artery_clips"]} | Bed:{tel["bed_fibers_intact"]}/{tel["bed_fibers_total"]} | ThermInj:{tel["thermal_injuries"]} | Ext:{tel["gb_extraction_mm"]:.1f}mm',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel_final = last_info['telemetry']
    if render_fn is not None:
        frames.append(render_fn(sim, [
            f'{"RECOVERED & COMPLETE" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={len(actions)}',
            f'Hemostasis:{tel_final["hemostasis_count"]} | Aspirated:{tel_final["aspirated_blood_ml"]:.2f}mL | Saline:{tel_final["irrigated_saline_ml"]:.2f}mL | Wash:{tel_final["lens_wash_count"]}',
            f'BloodPool:{tel_final["blood_pool_ml"]:.2f}mL | Bleeders:{tel_final["active_bleeders"]} | ThermInj:{tel_final["thermal_injuries"]} | Ext:{tel_final["gb_extraction_mm"]:.1f}mm',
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
        images = np.asarray(images, dtype = np.uint8) if images else None,
        is_corrective = np.asarray(is_corr_list, dtype = np.int64),
        corrective_ids = np.asarray(corr_id_list, dtype = np.int64),
    )


def run_unsafe_cut_demo(*, cut_artery: bool = True, cut_duct: bool = True, seed: int = 0) -> tuple[CholeSim, dict]:
    """Cut unclipped cystic vessels to verify physical pulsatile hemorrhage & bile leak."""
    env = CholecystectomyEnv(randomize_scale = 0.0, max_steps = 180)
    env.reset(seed = seed)
    sim = env.sim
    q_l = env._inst_quat[0].copy()
    l_bite_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.0085]))

    gb_com, gb_neck = sim.gb_com_and_neck()
    grasp_pt = 0.55 * gb_neck + 0.45 * gb_com

    def move(pl, jl, pr, qr, jr, n):
        p0, r0 = env._inst_pos[0].copy(), env._inst_pos[1].copy()
        qr0 = env._inst_quat[1].copy()
        for k in range(1, n + 1):
            a = k / n
            env.step(env.compute_relative_action((p0 * (1 - a) + pl * a, q_l, jl), (r0 * (1 - a) + pr * a, quat_nlerp(qr0, qr, a), jr)), right_tool = TOOL_SCISSORS)

    p_l = grasp_pt - l_bite_off
    p_l_ret = (grasp_pt + np.array([0.005, -0.002, 0.003])) - l_bite_off
    q_r0 = env._inst_quat[1].copy()
    move(p_l, 1.0, env._inst_pos[1].copy(), q_r0, 1.0, 10)
    move(p_l, 0.0, env._inst_pos[1].copy(), q_r0, 1.0, 5)
    move(p_l_ret, 0.0, env._inst_pos[1].copy(), q_r0, 1.0, 10)

    for active, vid in ((cut_artery, 2), (cut_duct, 1)):
        if active:
            pts = sim.vessel_state(vid)['pos']
            q_al = vessel_jaw_quat(pts, 8)
            fwd = quat_rotate(q_al, np.array([0.0, 0.0, 1.0]))
            r_off = fwd * 0.0080
            cut_pt = 0.5 * (pts[8] + pts[9])
            move(p_l_ret, 0.0, (cut_pt - fwd * 0.009) - r_off, q_al, 1.0, 8)
            move(p_l_ret, 0.0, cut_pt - r_off, q_al, 1.0, 6)
            move(p_l_ret, 0.0, cut_pt - r_off, q_al, 0.0, 5)
            move(p_l_ret, 0.0, (cut_pt - fwd * 0.010) - r_off, q_al, 1.0, 6)

    move(p_l_ret, 0.0, env._inst_pos[1].copy(), env._inst_quat[1].copy(), 1.0, 40)
    return sim, sim.telemetry()
