from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from SRT_H.envs.common import quat_from_z_dir, quat_nlerp, quat_rotate
from SRT_H.envs.inguinal_hernia.engine import (
    HerniaSim,
    TOOL_NAMES,
    TOOL_SUCTION_IRRIGATOR,
    TOOL_TACKER,
)
from SRT_H.envs.inguinal_hernia.env import CORRECTIVE_TO_RIGHT_TOOL, HERNIA_CORRECTIVE_COMMANDS, HERNIA_PHASES, InguinalHerniaEnv, PHASE_TO_RIGHT_TOOL

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

@dataclass
class HerniaDemo:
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

# Markovian phase logic & closed-loop surgical expert

def live_hernia_phase(tel: dict, lm: dict[str, np.ndarray], anatomy_offset: np.ndarray) -> int:
    # Phases 10-11: peritoneal flap closure after all 3 safe mesh tacks are placed
    if tel['tack_cooper'] and tel['tack_medial_sup'] and tel['tack_lateral_sup']:
        if tel['flap_reapprox_frac'] < 0.72 and not (tel['flap_med_tacked'] or tel['flap_lat_tacked']):
            return 10
        return 11

    # Phases 0-1: grasp & incise/peel peritoneal flap
    if tel['flap_fibers_intact'] > 0 or (tel['flap_peel_frac'] < 0.42 and not tel['sac_reduced'] and tel['sac_fibers_intact'] == tel['sac_fibers_total']):
        if tel['left_grasp_target'] != 2 and tel['flap_fibers_intact'] > 0:
            return 0
        return 1

    # Phases 2-4: grasp hernia sac, dissect sac-neck adhesions, reduce sac out of defect
    if not tel['sac_reduced']:
        if tel['left_grasp_target'] != 1:
            return 2
        if tel['sac_fibers_intact'] > 1:
            return 3
        return 4

    # Phases 7-9: safe landmark helical tacking once mesh is positioned (or tacking has begun)
    if tel['mesh_tacks'] > 0 or tel['mesh_positioned']:
        if not tel['tack_cooper']:
            return 7
        if not tel['tack_medial_sup']:
            return 8
        return 9

    # Phases 5-6: grasp medial mesh edge -> bimanually unfurl & flatten laterally across orifice
    med_thresh = 0.012 if tel['is_direct'] else 0.004
    if tel['left_grasp_target'] != 3 or lm['mesh_medial'][0] > med_thresh + float(anatomy_offset[0]):
        return 5
    return 6


def live_hernia_corrective(tel: dict, *, cur_right_tool: int = -1) -> int | None:
    """Returns active corrective recovery command index (`HERNIA_CORRECTIVE_COMMANDS`), or `None` if clean."""
    washing = cur_right_tool == TOOL_SUCTION_IRRIGATOR and tel.get('lens_splatter', 0.0) > 0.02
    if tel.get('lens_splatter', 0.0) >= 0.18 or washing:
        return 2
    pool_ml = tel.get('blood_pool_ml', 0.0)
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
    inst_jaw: float,
    target_pt: np.ndarray,
    q_tack: np.ndarray,
    *,
    barrel_len: float = 0.011,
    standoff: float = 0.012,
    xy_tol: float = 0.0034,
) -> tuple[np.ndarray, float, np.ndarray]:
    """Back out along -y with trigger armed (open), laterally align, advance into mesh/wall, fire trigger."""
    fwd = quat_rotate(q_tack, np.array([0.0, 0.0, 1.0]))
    tip_now = inst_pos + quat_rotate(inst_quat, np.array([0.0, 0.0, barrel_len]))
    lat_err = float(np.hypot(tip_now[0] - target_pt[0], tip_now[2] - target_pt[2]))
    depth_err = float(target_pt[1] - tip_now[1])
    q_align = abs(float(np.dot(inst_quat, q_tack)))
    off = fwd * barrel_len

    # Re-open trigger if laterally misaligned or moving to a fresh tack point
    if lat_err > xy_tol or q_align < 0.96:
        return target_pt - fwd * standoff, 1.0, off
    # Advance barrel forward into contact with mesh/wall while trigger still armed
    if depth_err > 0.0028:
        return target_pt + fwd * 0.0018, 1.0, off
    # Fire helical tack trigger (squeeze closed against wall)
    return target_pt + fwd * 0.0018, 0.0, off


def hernia_expert_step(
    env: InguinalHerniaEnv,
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
    phase = live_hernia_phase(tel, lm, off)
    corr_id = live_hernia_corrective(tel, cur_right_tool = env._right_tool)

    q_l = env._inst_quat[0].copy()
    q_r = env._inst_quat[1].copy()
    q_l_des = quat_from_z_dir(np.array([0.36, 0.90, 0.24]))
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
        # Hold left arm steady (preserve any active flap/sac/mesh grasp) during emergency recovery
        l_clevis_tgt = env._inst_pos[0].copy()
        jl_hold = 0.0 if tel['left_grasp_target'] > 0 else 1.0
        if corr_id == 2:
            wash_tgt = np.array([0.008, -0.022, 0.032]) + off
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
            jr = 0.52  # atraumatic neutral tamponade press against oozing preperitoneal wall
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

    # Left arm (Arm 0) & Right arm (Arm 1) Markovian control per surgical phase

    if phase == 0:
        # Grasp superior peritoneal flap edge
        tgt = lm['perit_top'] + np.array([0.0, -0.0005, -0.0005])
        tl_tgt = tgt
        jl = 0.0 if (tel['left_grasp_target'] == 2 or np.linalg.norm(bite_l - tgt) < 0.0054) else 1.0
        tr_tgt = np.array([-0.024, -0.008, 0.044]) + off
        jr = 1.0

    elif phase == 1:
        # Left retracts peritoneal flap down & posteriorly; Right scissors incises superior peel fibers
        tl_tgt = np.array([0.000, -0.008, 0.017]) + off
        jl = 0.0
        fibs = sim.fibers()
        mask = fibs['intact'] & (fibs['kind'] == 0)
        if np.any(mask):
            mids = fibs['ab'][mask].mean(axis = 1)
            tr_tgt = mids[int(np.argmin(mids[:, 0]))]
            r_bite_off = quat_rotate(q_r, np.array([0.0, 0.0, bite_depth_scissors]))
            tip_r = env._inst_pos[1] + r_bite_off
            near = float(np.linalg.norm(tip_r - tr_tgt)) < 0.0055
            jr = 0.0 if (near and env._inst_jaw[1] > 0.45) else 1.0
        else:
            tr_tgt = np.array([0.024, -0.015, 0.036]) + off
            jr = 1.0

    elif phase == 2:
        # Release flap if held, retract slightly clear of Triangle of Doom, then grasp herniated sac
        if tel['left_grasp_target'] != 0 and tel['left_grasp_target'] != 1:
            tl_tgt = bite_l + np.array([0.0, -0.007, 0.005])
            jl = 1.0
        else:
            sac_tgt = lm['sac_com'] + np.array([0.0, -0.0032, 0.0])
            if bite_l[2] < lm['defect_center'][2] - 0.008 and bite_l[1] > -0.004 + float(off[1]):
                tl_tgt = np.array([sac_tgt[0], -0.008 + float(off[1]), sac_tgt[2]])
                jl = 1.0
            else:
                tl_tgt = sac_tgt
                jl = 0.0 if (tel['left_grasp_target'] == 1 or np.linalg.norm(bite_l - sac_tgt) < 0.0046) else 1.0
        tr_tgt = np.array([0.018, -0.016, 0.028]) + off
        jr = 1.0

    elif phase == 3:
        # Gentle traction on hernia sac while Right Maryland dissector spreads sac-neck adhesions
        tx = 0.002 if tel['is_direct'] else -0.002
        tl_tgt = lm['defect_center'] + np.array([tx, -0.009, -0.001])
        jl = 0.0
        fibs = sim.fibers()
        mask = fibs['intact'] & (fibs['kind'] == 1)
        if np.any(mask):
            mids = fibs['ab'][mask].mean(axis = 1)
            tr_tgt = mids[int(np.argmin(mids[:, 0]))]
            d_fib = float(np.linalg.norm(bite_r - tr_tgt))
            # For direct hernia (medial to inferior epigastric), clear posteriorly while crossing epigastric vessels
            if tel['is_direct'] and bite_r[0] > -0.003 + float(off[0]) and bite_r[1] > 0.006 + float(off[1]):
                tr_tgt = np.array([tr_tgt[0], 0.004 + float(off[1]), tr_tgt[2]])
                jr = 0.0
            elif d_fib < 0.0095:
                jr = 0.0 if (d_fib < 0.0028 and env._inst_jaw[1] > 0.85) else 1.0
            else:
                jr = 0.0
        else:
            tr_tgt = np.array([0.024, -0.014, 0.030]) + off
            jr = 1.0

    elif phase == 4:
        # Reduce hernia sac cleanly out of defect pocket posteriorly-inferiorly
        rx = 0.004 if tel['is_direct'] else -0.010
        tl_tgt = lm['defect_center'] + np.array([rx, -0.019, -0.013])
        jl = 0.0
        tr_tgt = np.array([0.024, -0.016, 0.032]) + off
        jr = 1.0

    elif phase == 5:
        # Left releases sac, grabs medial edge of horizontally folded mesh scroll, drapes medially across defect
        def_z = float(lm['defect_center'][2])
        if tel['left_grasp_target'] != 0 and tel['left_grasp_target'] != 3:
            tl_tgt = bite_l + np.array([0.0, -0.006, 0.006])
            jl = 1.0
        elif tel['left_grasp_target'] != 3:
            m_tgt = lm['mesh_medial'] + np.array([0.001, -0.001, 0.0])
            tl_tgt = m_tgt
            jl = 0.0 if float(np.linalg.norm(bite_l - m_tgt)) < 0.0062 else 1.0
        else:
            tl_tgt = np.array([-0.025 + float(off[0]), 0.0082 + float(off[1]), def_z - 0.001])
            jl = 0.0
        # Stage Right near lateral edge of mesh scroll
        tr_tgt = lm['mesh_lateral'] + np.array([0.002, -0.004, 0.0])
        jr = 1.0

    elif phase == 6:
        # True bimanual mesh unrolling & flattening taut against anterior abdominal wall!
        def_z = float(lm['defect_center'][2])
        x_l_hold = -0.0322 if tel['is_direct'] else -0.0285
        tl_tgt = np.array([x_l_hold + float(off[0]), 0.0138 + float(off[1]), def_z - 0.001])
        jl = 0.0
        if tel['right_grasp_target'] != 3:
            lat_tgt = lm['mesh_lateral'] + np.array([-0.001, -0.001, 0.0])
            tr_tgt = lat_tgt
            jr = 0.0 if float(np.linalg.norm(bite_r - lat_tgt)) < 0.0064 else 1.0
        else:
            tr_tgt = np.array([0.0315 + float(off[0]), 0.0138 + float(off[1]), def_z - 0.001])
            jr = 0.0

    elif phase in (7, 8, 9):
        # Safe landmark helical tacking (Cooper's -> Medial-Superior -> Lateral-Superior)
        q_r_des = q_tack
        x_med_hold = -0.0330 if tel['is_direct'] else -0.0270
        y_med_hold = 0.0126 if tel['is_direct'] else 0.0108
        if phase == 7:
            # Left holds medial border at neutral height while tacker pins inferior Cooper's ligament
            tl_tgt = np.array([x_med_hold, y_med_hold, 0.031 if tel['is_direct'] else 0.032]) + off
            jl = 0.0 if tel['left_grasp_target'] == 3 else 1.0
            tack_pt = np.array([-0.021, 0.0120, 0.0165]) + off
        elif phase == 8:
            # Left gently tensions medial border supero-medially so mesh stays taut (zero slack buckle) for medial-superior tack
            tl_tgt = np.array([x_med_hold, y_med_hold, 0.036 if tel['is_direct'] else 0.032]) + off
            jl = 0.0 if tel['left_grasp_target'] == 3 else 1.0
            tack_pt = np.array([-0.017, 0.0120, 0.0410]) + off
        else:
            # Left holds medial side taut while tacker pins lateral-superior transversalis fascia (well above Triangle of Pain!)
            tl_tgt = np.array([x_med_hold + 0.001, y_med_hold, 0.034 if tel['is_direct'] else 0.032]) + off
            jl = 0.0 if tel['left_grasp_target'] == 3 else 1.0
            tack_pt = np.array([0.019, 0.0120, 0.0415]) + off

        tr_tgt, jr, r_bite_off = _tacker_approach(env._inst_pos[1], q_r, env._inst_jaw[1], tack_pt, q_tack)

    elif phase == 10:
        # Release mesh, grasp lowered peritoneal flap edge, and pull it back up over surgical mesh
        if tel['left_grasp_target'] != 0 and tel['left_grasp_target'] != 2:
            tl_tgt = bite_l + np.array([0.0, -0.008, -0.006])
            jl = 1.0
        elif tel['left_grasp_target'] != 2:
            p_tgt = lm['perit_top'] + np.array([0.0, -0.001, 0.001])
            tl_tgt = p_tgt
            jl = 0.0 if float(np.linalg.norm(bite_l - p_tgt)) < 0.0068 else 1.0
        else:
            tl_tgt = np.array([0.000, 0.0075, 0.0445]) + off
            jl = 0.0
        tr_tgt = np.array([0.025, -0.018, 0.036]) + off
        jr = 1.0

    else:
        # Phase 11: hold peritoneal flap approximated & fire medial-superior + lateral-superior closure tacks
        q_r_des = q_tack
        if tel['left_grasp_target'] == 2:
            # Shift medial -> slightly lateral after medial flap tack lands to elevate lateral flap edge cleanly
            hold_x = 0.009 if tel['flap_med_tacked'] else -0.002
            tl_tgt = np.array([hold_x, 0.0095, 0.0450]) + off
            jl = 0.0
        else:
            p_tgt = lm['perit_top']
            tl_tgt = p_tgt
            jl = 0.0 if float(np.linalg.norm(bite_l - p_tgt)) < 0.0052 else 1.0

        if not tel['flap_med_tacked']:
            tack_pt = np.array([-0.014, 0.0108, 0.0425]) + off
        else:
            tack_pt = np.array([0.018, 0.0108, 0.0420]) + off
        tr_tgt, jr, r_bite_off = _tacker_approach(env._inst_pos[1], q_r, env._inst_jaw[1], tack_pt, q_tack)

    act = env.compute_relative_action(
        (clamp_step(env._inst_pos[0], tl_tgt - l_bite_off), quat_nlerp(q_l, q_l_des, quat_interp_alpha), jl),
        (clamp_step(env._inst_pos[1], tr_tgt - r_bite_off), quat_nlerp(q_r, q_r_des, quat_interp_alpha), jr),
    )
    return act, phase, None, PHASE_TO_RIGHT_TOOL[phase]


def hernia_expert_action(env: InguinalHerniaEnv, **kwargs) -> tuple[np.ndarray, int]:
    act, phase, _corr, _tool = hernia_expert_step(env, **kwargs)
    return act, phase


def collect_hernia_hemorrhage_recovery_demo(
    env: InguinalHerniaEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0020,
    hernia_type: str = 'indirect',
    trigger_step: int = 48,
    rate_ml_s: float = 2.4,
    initial_pool_ml: float = 4.6,
    splatter: float = 0.65,
    max_steps: int = 640,
    render_fn: Callable[[HerniaSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> HerniaDemo:
    """Closed-loop TAPP hernia demo with mid-procedure preperitoneal hemorrhage, lens splatter,
    saline wash, suction-irrigation lavage, direct tamponade hemostasis, and full mesh/flap completion."""
    if env is None:
        env = InguinalHerniaEnv(
            randomize_scale = randomize_scale,
            hernia_type = hernia_type,
            max_steps = max_steps,
            complication_config = dict(
                kind = 'preperitoneal_bleed',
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
        act, phase, corr_id, desired_tool = hernia_expert_step(env)
        is_c = 1 if corr_id is not None else 0
        c_lbl = int(corr_id) if corr_id is not None else 0
        cmd_str = HERNIA_CORRECTIVE_COMMANDS[c_lbl] if is_c else HERNIA_PHASES[phase]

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
                f'TAPP Hemorrhage Recovery Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                f'{tag}: {cmd_str}',
                f'Pool:{tel["blood_pool_ml"]:.2f}mL B / {tel["saline_pool_ml"]:.2f}mL S | Bleeders:{tel["active_bleeders"]} | Hemo:{tel["hemostasis_count"]} | Splatter:{tel["lens_splatter"]:.2f}',
                f'Cov:{int(100 * tel["defect_coverage_frac"])}% | MeshTacks:{tel["mesh_tacks"]}/3 | FlapClose:{tel["flap_tacks"]}/2',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel_final = last_info['telemetry']
    return HerniaDemo(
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


def collect_hernia_demo(
    env: InguinalHerniaEnv | None = None,
    *,
    seed: int = 0,
    randomize_scale: float = 0.0022,
    hernia_type: str = 'indirect',
    speed_frac: float = 0.85,
    render_fn: Callable[[HerniaSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> HerniaDemo:
    env = default(env, InguinalHerniaEnv(randomize_scale = randomize_scale, hernia_type = hernia_type, max_steps = 460))
    obs, last_info = env.reset(seed = seed)
    sim = env.sim

    states, tactiles, actions, phase_ids, phases, right_tools, frames, images = [], [], [], [], [], [], [], []
    is_success = False

    for step_idx in range(env.max_steps):
        act, phase_id = hernia_expert_action(env, speed_frac = speed_frac)
        tool = PHASE_TO_RIGHT_TOOL[phase_id]
        phase_str = HERNIA_PHASES[phase_id]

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
                f'TAPP {tel["hernia_type"].upper()} Hernia Seed {seed} | Step {step_idx:3d} | {TOOL_NAMES[tool]}',
                f'Phase {phase_id}: {phase_str}',
                f'Flap:{tel["flap_fibers_intact"]}/{tel["flap_fibers_total"]} | SacRed:{int(tel["sac_reduced"])} | Cov:{int(100 * tel["defect_coverage_frac"])}% | MeshTacks:{tel["mesh_tacks"]}/3',
                f'FlapClose:{tel["flap_tacks"]}/2 | Blood:{tel["blood_loss_ml"]:.2f}mL | Doom:{int(tel["iliac_injured"])} Pain:{int(tel["nerve_injured"])}',
            ]))
        if term or trunc:
            is_success = bool(last_info['is_success'])
            break

    tel_final = last_info['telemetry']
    if exists(render_fn):
        frames.append(render_fn(sim, [
            f'{"TAPP HERNIA REPAIR COMPLETE (SAFE)" if is_success else "INCOMPLETE"} | Seed {seed} | Steps={len(actions)}',
            f'Sac Reduced:{tel_final["sac_reduced"]} | Coverage:{int(100 * tel_final["defect_coverage_frac"])}% | Mesh Tacks:{tel_final["mesh_tacks"]} | Flap Tacks:{tel_final["flap_tacks"]}',
            f'Blood:{tel_final["blood_loss_ml"]:.2f}mL | Iliac:{tel_final["iliac_injured"]} | Nerve:{tel_final["nerve_injured"]} | Epi:{tel_final["epigastric_injured"]}',
        ]))

    return HerniaDemo(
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

# safety violation demo (Triangle of Doom arterial bleed & Triangle of Pain nerve injury)

def run_unsafe_hernia_demo(
    *,
    tack_triangle_of_doom: bool = True,
    tack_triangle_of_pain: bool = True,
    seed: int = 0,
) -> tuple[HerniaSim, dict]:
    """Demonstrates iatrogenic tacking in the Triangle of Doom (External Iliac hemorrhage)
    and/or Triangle of Pain (Inguinal Nerve entrapment) after peeling the peritoneal flap."""
    env = InguinalHerniaEnv(randomize_scale = 0.0, max_steps = 260)
    env.reset(seed = seed)
    sim = env.sim

    # First peel the peritoneal flap so the danger triangles are fully visible
    for _ in range(95):
        act, ph = hernia_expert_action(env, speed_frac = 0.75)
        env.step(act, right_tool = PHASE_TO_RIGHT_TOOL[ph])
        if sim.telemetry()['flap_fibers_intact'] == 0 and sim.telemetry()['flap_peel_frac'] >= 0.78:
            break

    q_tack = quat_from_z_dir(np.array([0.0, 0.99, 0.14]))
    q_l = env._inst_quat[0].copy()
    p_l_hold = env._inst_pos[0].copy()

    def fire_at(target_pt: np.ndarray):
        before_unsafe = sim.telemetry()['unsafe_tacks']
        for _ in range(32):
            tr_tgt, jr, r_off = _tacker_approach(env._inst_pos[1], env._inst_quat[1], env._inst_jaw[1], target_pt, q_tack)
            d = (tr_tgt - r_off) - env._inst_pos[1]
            dn = float(np.linalg.norm(d))
            step_p = env._inst_pos[1] + (d * (0.0038 / dn) if dn > 0.0038 else d)
            act = env.compute_relative_action((p_l_hold, q_l, 0.0), (step_p, quat_nlerp(env._inst_quat[1], q_tack, 0.5), jr))
            env.step(act, right_tool = TOOL_TACKER)
            if sim.telemetry()['unsafe_tacks'] > before_unsafe:
                break
        # Open & pull back to re-arm tacker
        for _ in range(8):
            back = env._inst_pos[1] + np.array([0.0, -0.003, 0.0])
            act = env.compute_relative_action((p_l_hold, q_l, 0.0), (back, q_tack, 1.0))
            env.step(act, right_tool = TOOL_TACKER)

    if tack_triangle_of_doom:
        iliac_mid = sim.vessel_state(0)['pos'][5].copy()
        fire_at(iliac_mid)

    if tack_triangle_of_pain:
        n0, _ = sim.nerves()
        nerve_mid = n0[4].copy()
        fire_at(nerve_mid)

    # Let arterial hemorrhage droplets spray visibly
    for _ in range(36):
        act = env.compute_relative_action((p_l_hold, q_l, 0.0), (env._inst_pos[1], q_tack, 1.0))
        env.step(act, right_tool = TOOL_TACKER)

    return sim, sim.telemetry()
