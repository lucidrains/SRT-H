from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from SRT_H.envs.common import quat_from_z_dir, quat_nlerp, quat_rotate
from SRT_H.envs.ventral_hernia.engine import (
    TOOL_NAMES,
    TOOL_SCISSORS,
    TOOL_SUCTION_IRRIGATOR,
    TOOL_TACKER,
    VentralSim,
)
from SRT_H.envs.ventral_hernia.env import CORRECTIVE_TO_RIGHT_TOOL, PHASE_TO_RIGHT_TOOL, VENTRAL_CORRECTIVE_COMMANDS, VENTRAL_PHASES, VentralHerniaEnv

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

@dataclass
class VentralDemo:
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

# Markovian phase logic & closed-loop IPOM-Plus surgical expert

def live_ventral_phase(tel: dict, lm: dict[str, np.ndarray], anatomy_offset: np.ndarray) -> int:
    # Phases 0-2: gentle bowel countertraction, sharp cold adhesiolysis, safe bowel reduction
    if not tel['bowel_reduced']:
        if tel['adhesions_intact'] > 0:
            if tel['left_grasp_target'] != 1:
                return 0
            return 1
        return 2

    # Phases 3-5: IPOM-Plus primary midline fascial defect closure (3 trans-fascial stitches!)
    if not tel['fascia_closed']:
        return min(5, 3 + tel['fascial_stitches'])

    # Phases 8-11: Double-Crown helical tacking once composite mesh is flat & positioned (or tacking started)
    if tel['safe_tacks'] > 0 or tel['mesh_positioned']:
        if not (tel['tack_inner_l'] and tel['tack_inner_r']):
            return 8
        if not (tel['tack_outer_sup_l'] and tel['tack_outer_sup_r']):
            return 9
        if not tel['tack_outer_inf_l']:
            return 10
        return 11

    # Phases 6-7: grasp folded composite barrier mesh -> bimanually unfurl & flatten over closed defect
    if tel['left_grasp_target'] != 2 or lm['mesh_medial'][0] > 0.006 + float(anatomy_offset[0]):
        return 6
    return 7


def live_ventral_corrective(tel: dict, *, cur_right_tool: int = -1) -> int | None:
    """Returns active corrective recovery command index (`VENTRAL_CORRECTIVE_COMMANDS`), or `None` if clean."""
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


def _tacker_approach(
    inst_pos: np.ndarray,
    inst_quat: np.ndarray,
    target_pt: np.ndarray,
    q_tack: np.ndarray,
    *,
    barrel_len: float = 0.011,
    standoff: float = 0.012,
    xy_tol: float = 0.0036,
) -> tuple[np.ndarray, float, np.ndarray]:
    fwd = quat_rotate(q_tack, np.array([0.0, 0.0, 1.0]))
    tip_now = inst_pos + quat_rotate(inst_quat, np.array([0.0, 0.0, barrel_len]))
    lat_err = float(np.hypot(tip_now[0] - target_pt[0], tip_now[2] - target_pt[2]))
    depth_err = float(target_pt[1] - tip_now[1])
    q_align = abs(float(np.dot(inst_quat, q_tack)))
    off = fwd * barrel_len

    if lat_err > xy_tol or q_align < 0.96:
        return target_pt - fwd * standoff, 1.0, off
    if depth_err > 0.0028:
        return target_pt + fwd * 0.0018, 1.0, off
    return target_pt + fwd * 0.0018, 0.0, off


def ventral_expert_step(
    env: VentralHerniaEnv,
    *,
    speed_frac: float = 0.85,
    bite_depth_left: float = 0.0085,
    bite_depth_right: float = 0.0085,
    bite_depth_scissors: float = 0.0105,
    quat_interp_alpha: float = 0.5,
) -> tuple[np.ndarray, int, int | None, int]:
    sim = env.sim
    tel = sim.telemetry()
    lm = sim.landmarks()
    off = env._anatomy_offset
    phase = live_ventral_phase(tel, lm, off)
    corr_id = live_ventral_corrective(tel, cur_right_tool = env._right_tool)

    q_l = env._inst_quat[0].copy()
    q_r = env._inst_quat[1].copy()
    q_l_des = quat_from_z_dir(np.array([0.32, 0.92, 0.22]))
    q_r_des = quat_from_z_dir(np.array([-0.28, 0.94, 0.18]))
    q_tack = quat_from_z_dir(np.array([0.0, 0.99, 0.14]))

    l_bite_off = quat_rotate(q_l, np.array([0.0, 0.0, bite_depth_left]))
    r_bite_off = quat_rotate(q_r, np.array([0.0, 0.0, bite_depth_right]))
    bite_l = env._inst_pos[0] + l_bite_off
    bite_r = env._inst_pos[1] + r_bite_off

    max_step = env.pos_step_scale * speed_frac

    def clamp_step(cur, des):
        d = des - cur
        dn = float(np.linalg.norm(d))
        return cur + d * (max_step / dn) if dn > max_step else des

    if corr_id is not None:
        fl = sim.fluid_state()
        r_tool = CORRECTIVE_TO_RIGHT_TOOL[corr_id]
        r_tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
        tip_r = env._inst_pos[1] + r_tip_off
        l_clevis_tgt = env._inst_pos[0].copy()
        jl_hold = 0.0 if tel['left_grasp_target'] > 0 else 1.0
        if corr_id == 2:
            wash_tgt = np.array([0.006, -0.022, 0.032]) + off
            jr = 1.0 if float(np.linalg.norm(tip_r - wash_tgt)) < 0.012 else 0.52
            r_clevis_tgt = wash_tgt - r_tip_off
        elif corr_id == 0:
            pool_tgt = (fl['pool_pos'] + np.array([0.0, 0.0, -0.0020])) if fl['has_pool'] else (np.array([0.000, -0.004, 0.008]) + off)
            dist = float(np.linalg.norm(tip_r - pool_tgt))
            if dist > 0.012:
                jr = 0.52
            elif tel['blood_pool_ml'] > 2.6 and tel['irrigated_saline_ml'] < 0.9:
                jr = 1.0
            else:
                jr = 0.0
            r_clevis_tgt = pool_tgt - r_tip_off
        else:
            bl_tgt = fl['bleeder_pos'] + np.array([0.0, -0.0020, 0.0])
            jr = 0.52  # atraumatic neutral tamponade press against oozing abdominal wall bed
            r_clevis_tgt = bl_tgt - r_tip_off
        act = env.compute_relative_action(
            (clamp_step(env._inst_pos[0], l_clevis_tgt), quat_nlerp(q_l, q_l_des, quat_interp_alpha), jl_hold),
            (clamp_step(env._inst_pos[1], r_clevis_tgt), quat_nlerp(q_r, q_r_des, quat_interp_alpha), jr),
        )
        return act, phase, corr_id, r_tool

    tl_tgt = bite_l.copy()
    jl = 1.0
    tr_tgt = bite_r.copy()
    jr = 1.0

    if phase == 0:
        # Grasp adherent small bowel loop gently for countertraction
        tgt = lm['bowel_com'] + np.array([0.0, -0.0032, -0.0015])
        tl_tgt = tgt
        jl = 0.0 if (tel['left_grasp_target'] == 1 or np.linalg.norm(bite_l - tgt) < 0.0062) else 1.0
        tr_tgt = np.array([0.022, -0.016, 0.044]) + off
        jr = 1.0

    elif phase == 1:
        # Gentle inferior-posterior bowel traction while cold scissors lyses adhesions close to abdominal wall
        tl_tgt = lm['defect_center'] + np.array([-0.002, -0.0155, -0.0125])
        jl = 0.0
        fibs = sim.fibers()
        if np.any(fibs['intact']):
            ab = fibs['ab'][fibs['intact']]
            # Aim near abdominal wall insertion (72%) so cold scissor tips stay clear of bowel serosa!
            pts = 0.28 * ab[:, 0] + 0.72 * ab[:, 1]
            tr_tgt = pts[int(np.argmin(pts[:, 0]))]
            r_bite_off = quat_rotate(q_r, np.array([0.0, 0.0, bite_depth_scissors]))
            tip_r = env._inst_pos[1] + r_bite_off
            near = float(np.linalg.norm(tip_r - tr_tgt)) < 0.0058
            jr = 0.0 if (near and env._inst_jaw[1] > 0.45) else 1.0
        else:
            tr_tgt = np.array([0.024, -0.016, 0.042]) + off
            jr = 1.0

    elif phase == 2:
        # Reduce freed small bowel safely posteriorly-inferiorly well clear of the midline defect
        if tel['left_grasp_target'] != 1:
            tgt = lm['bowel_com'] + np.array([0.0, -0.0030, -0.0010])
            tl_tgt = tgt
            jl = 0.0 if float(np.linalg.norm(bite_l - tgt)) < 0.0062 else 1.0
        else:
            tl_tgt = np.array([-0.004, -0.0165, 0.0115]) + off
            jl = 0.0
        tr_tgt = np.array([0.024, -0.016, 0.042]) + off
        jr = 1.0

    elif phase in (3, 4, 5):
        # IPOM-Plus Primary Midline Fascial Closure (3 intracorporeal trans-fascial stitches with curved needle!)
        tl_tgt = np.array([-0.022, -0.016, 0.014]) + off
        jl = 1.0
        sts = sim.stitches()
        st_idx = min(2, phase - 3)
        r_bite_off = quat_rotate(q_r, np.array([-0.0032, 0.0052, 0.0146]))
        if not sts['placed'][st_idx]:
            p_l, p_r = sts['ab'][st_idx, 0], sts['ab'][st_idx, 1]
            # Drive curved needle cleanly across right fascial lip -> left fascial lip
            tr_tgt = p_r if not sts['right_bitten'][st_idx] else p_l
            jr = 0.0
        else:
            # All 3 stitches placed: hold briefly clear while XPBD suture tension cinches midline lips shut
            tr_tgt = np.array([0.022, -0.010, 0.036]) + off
            jr = 0.0

    elif phase == 6:
        # Grasp medial edge of folded composite barrier mesh and pull medially across closed defect
        if tel['left_grasp_target'] != 0 and tel['left_grasp_target'] != 2:
            tl_tgt = bite_l + np.array([0.0, -0.006, 0.006])
            jl = 1.0
        elif tel['left_grasp_target'] != 2:
            m_tgt = lm['mesh_medial'] + np.array([0.001, -0.001, 0.0])
            tl_tgt = m_tgt
            jl = 0.0 if float(np.linalg.norm(bite_l - m_tgt)) < 0.0065 else 1.0
        else:
            tl_tgt = np.array([-0.032, 0.0082, 0.032]) + off
            jl = 0.0
        tr_tgt = lm['mesh_lateral'] + np.array([0.002, -0.004, 0.0])
        jr = 1.0

    elif phase == 7:
        # True bimanual unfurling & flattening of composite barrier mesh taut against anterior abdominal wall
        tl_tgt = np.array([-0.0315, 0.0142, 0.033]) + off
        jl = 0.0
        if tel['right_grasp_target'] != 2:
            lat_tgt = lm['mesh_lateral'] + np.array([-0.001, -0.001, 0.0])
            tr_tgt = lat_tgt
            jr = 0.0 if float(np.linalg.norm(bite_r - lat_tgt)) < 0.0068 else 1.0
        else:
            tr_tgt = np.array([0.0360, 0.0142, 0.033]) + off
            jr = 0.0

    else:
        # Phases 8-11: Double-Crown Helical Tacking (2 Inner Crown + 4 Outer Crown, avoiding bilateral epigastrics!)
        q_r_des = q_tack
        if phase == 8:
            tl_tgt = np.array([-0.0320, 0.0132, 0.032]) + off
            jl = 0.0 if tel['left_grasp_target'] == 2 else 1.0
            tack_pt = np.array([-0.011, 0.0128, 0.032]) + off if not tel['tack_inner_l'] else np.array([0.011, 0.0128, 0.032]) + off
        elif phase == 9:
            tl_tgt = np.array([-0.036, -0.014, 0.032]) + off
            jl = 1.0
            tack_pt = np.array([-0.0285, 0.0128, 0.0445]) + off if not tel['tack_outer_sup_l'] else np.array([0.0285, 0.0128, 0.0445]) + off
        elif phase == 10:
            tl_tgt = np.array([-0.036, -0.014, 0.032]) + off
            jl = 1.0
            tack_pt = np.array([-0.0285, 0.0128, 0.0185]) + off
        else:
            tl_tgt = np.array([-0.036, -0.014, 0.032]) + off
            jl = 1.0
            tack_pt = np.array([0.0285, 0.0128, 0.0185]) + off

        tr_tgt, jr, r_bite_off = _tacker_approach(env._inst_pos[1], q_r, tack_pt, q_tack)

    act = env.compute_relative_action(
        (clamp_step(env._inst_pos[0], tl_tgt - l_bite_off), quat_nlerp(q_l, q_l_des, quat_interp_alpha), jl),
        (clamp_step(env._inst_pos[1], tr_tgt - r_bite_off), quat_nlerp(q_r, q_r_des, quat_interp_alpha), jr),
    )
    return act, phase, None, PHASE_TO_RIGHT_TOOL[phase]


def ventral_expert_action(env: VentralHerniaEnv, **kwargs) -> tuple[np.ndarray, int]:
    act, phase, _corr, _tool = ventral_expert_step(env, **kwargs)
    return act, phase


def collect_ventral_hemorrhage_recovery_demo(
    env: VentralHerniaEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0018,
    trigger_step: int = 46,
    rate_ml_s: float = 2.4,
    initial_pool_ml: float = 4.6,
    splatter: float = 0.65,
    max_steps: int = 640,
    render_fn: Callable[[VentralSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> VentralDemo:
    """Closed-loop IPOM-Plus ventral hernia demo with mid-procedure adhesiolysis hemorrhage,
    lens splatter, saline wash, suction-irrigation lavage, direct tamponade hemostasis, and
    full primary fascial closure + double-crown mesh fixation."""
    if env is None:
        env = VentralHerniaEnv(
            randomize_scale = randomize_scale,
            max_steps = max_steps,
            complication_config = dict(
                kind = 'adhesiolysis_bleed',
                trigger_step = trigger_step,
                rate_ml_s = rate_ml_s,
                initial_pool_ml = initial_pool_ml,
                splatter = splatter,
            ),
        )
    obs, last_info = env.reset(seed = seed)
    sim = env.sim

    states, tactiles, actions, phase_ids, phases, right_tools = [], [], [], [], [], []
    is_corr_list, corr_id_list, frames, images = [], [], [], []
    is_success = False
    cur_tool = int(env._right_tool)
    prev_is_c = 0
    exchange_rem = 0

    for step_idx in range(max_steps):
        act, phase, corr_id, desired_tool = ventral_expert_step(env)
        is_c = 1 if corr_id is not None else 0
        c_lbl = int(corr_id) if corr_id is not None else 0
        cmd_str = VENTRAL_CORRECTIVE_COMMANDS[c_lbl] if is_c else VENTRAL_PHASES[phase]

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
                f'IPOM-Plus Hemorrhage Recovery Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                f'{tag}: {cmd_str}',
                f'Pool:{tel["blood_pool_ml"]:.2f}mL B / {tel["saline_pool_ml"]:.2f}mL S | Bleeders:{tel["active_bleeders"]} | Hemo:{tel["hemostasis_count"]} | Splatter:{tel["lens_splatter"]:.2f}',
                f'Stitches:{tel["fascial_stitches"]}/3 | Cov:{int(100 * tel["defect_coverage_frac"])}% | Crown:{tel["inner_tacks"]}/2+{tel["outer_tacks"]}/4',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel_final = last_info['telemetry']
    return VentralDemo(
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


def collect_ventral_demo(
    env: VentralHerniaEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0020,
    speed_frac: float = 0.85,
    render_fn: Callable[[VentralSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> VentralDemo:
    env = default(env, VentralHerniaEnv(randomize_scale = randomize_scale, max_steps = 460))
    obs, last_info = env.reset(seed = seed)
    sim = env.sim

    states, tactiles, actions, phase_ids, phases, right_tools, frames, images = [], [], [], [], [], [], [], []
    is_success = False

    for step_idx in range(env.max_steps):
        act, phase_id = ventral_expert_action(env, speed_frac = speed_frac)
        tool = PHASE_TO_RIGHT_TOOL[phase_id]
        phase_str = VENTRAL_PHASES[phase_id]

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
                f'IPOM-Plus Ventral Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                f'Phase {phase_id}: {phase_str}',
                f'Adh:{tel["adhesions_intact"]}/{tel["adhesions_total"]} | Stitches:{tel["fascial_stitches"]}/3 Gap:{tel["defect_gap_mm"]:.1f}mm | Cov:{int(100 * tel["defect_coverage_frac"])}%',
                f'Crown In:{tel["inner_tacks"]}/2 Out:{tel["outer_tacks"]}/4 | Blood:{tel["blood_loss_ml"]:.2f}mL | Ent:{tel["enteric_leak_ml"]:.2f}mL',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel_final = last_info['telemetry']
    if exists(render_fn):
        frames.append(render_fn(sim, [
            f'{"IPOM-PLUS VENTRAL REPAIR COMPLETE (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={len(actions)}',
            f'Fascia Closed:{tel_final["fascia_closed"]} (Gap {tel_final["defect_gap_mm"]:.1f}mm) | Cov:{int(100 * tel_final["defect_coverage_frac"])}% | Double Crown:{tel_final["inner_tacks"]}/2+{tel_final["outer_tacks"]}/4',
            f'Blood:{tel_final["blood_loss_ml"]:.2f}mL | Enteric:{tel_final["enteric_leak_ml"]:.2f}mL | BowelInj:{tel_final["bowel_injured"]} | EpiInj:{tel_final["epigastric_injured"]}',
        ]))

    return VentralDemo(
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

# safety violation demo (iatrogenic enterotomy + epigastric vessel tack hemorrhage)

def run_unsafe_ventral_demo(
    *,
    injure_bowel: bool = True,
    injure_epigastric: bool = True,
    seed: int = 0,
) -> tuple[VentralSim, dict]:
    """Demonstrates iatrogenic small bowel enterotomy (enteric leak) and/or rectus epigastric
    vessel tacking (pulsatile arterial bleed)."""
    env = VentralHerniaEnv(randomize_scale = 0.0, max_steps = 220)
    env.reset(seed = seed)
    sim = env.sim
    q_l = env._inst_quat[0].copy()
    p_l = env._inst_pos[0].copy()

    if injure_bowel:
        q_r = env._inst_quat[1].copy()
        bowel_pt = sim.landmarks()['bowel_com']
        fwd = quat_rotate(q_r, np.array([0.0, 0.0, 1.0]))
        for k in range(18):
            tgt_p = bowel_pt - fwd * 0.012
            d = tgt_p - env._inst_pos[1]
            dn = float(np.linalg.norm(d))
            step_p = env._inst_pos[1] + (d * (0.0040 / dn) if dn > 0.0040 else d)
            jr = 0.0 if dn < 0.0045 else 1.0
            act = env.compute_relative_action((p_l, q_l, 1.0), (step_p, q_r, jr))
            env.step(act, right_tool = TOOL_SCISSORS)
            if sim.telemetry()['bowel_injured']:
                break

    if injure_epigastric:
        q_tack = quat_from_z_dir(np.array([0.0, 0.99, 0.14]))
        epi_pt = sim.vessel_state(1)['pos'][6].copy()
        before_unsafe = sim.telemetry()['unsafe_tacks']
        for _ in range(32):
            tr_tgt, jr, r_off = _tacker_approach(env._inst_pos[1], env._inst_quat[1], epi_pt, q_tack)
            d = (tr_tgt - r_off) - env._inst_pos[1]
            dn = float(np.linalg.norm(d))
            step_p = env._inst_pos[1] + (d * (0.0040 / dn) if dn > 0.0040 else d)
            act = env.compute_relative_action((p_l, q_l, 1.0), (step_p, quat_nlerp(env._inst_quat[1], q_tack, 0.5), jr))
            env.step(act, right_tool = TOOL_TACKER)
            if sim.telemetry()['unsafe_tacks'] > before_unsafe:
                break

    for _ in range(34):
        act = env.compute_relative_action((p_l, q_l, 1.0), (env._inst_pos[1], env._inst_quat[1], 1.0))
        env.step(act, right_tool = TOOL_TACKER)

    return sim, sim.telemetry()
