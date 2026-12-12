"""Bimanual suturing/knot-tying teachers & analytic 3D surgical knot builders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from SRT_H.envs.common import quat_from_axis_angle, quat_mul, quat_rotate
from SRT_H.envs.suturing.engine import SutureConfig, SutureSim
from SRT_H.envs.suturing.env import SuturingEnv, _resample_polyline
from SRT_H.envs.suturing.topology import classify_knot, shaft_wrap_count

KNOT_TIE_PHASES: list[str] = [
    'position working end beside right driver barrel',
    'wrap suture over and around right driver barrel',
    'advance right jaws toward short tail tip',
    'grasp short tail with right driver jaws',
    'draw short tail through loop and cinch throw',
    'release jaws to verify locked knot',
]


@dataclass
class ClosedLoopDemo:
    states: np.ndarray
    tactiles: np.ndarray
    actions: np.ndarray
    phase_ids: np.ndarray
    phases: list[str]
    is_success: bool
    metrics: dict
    frames: list[np.ndarray]
    images: np.ndarray | None = None


@dataclass
class RolloutRecord:
    states: list[np.ndarray]
    tactiles: list[np.ndarray]
    actions: list[np.ndarray]
    phases: list[str]
    frames: list[np.ndarray]
    metrics: dict


# analytic 3D knot builders

def _build_torus_2_q_open(q: int, handed: int = 1, scale: float = 0.008, z_height: float = 0.020, tail_len: float = 0.026, n_pts: int = 96) -> np.ndarray:
    eps = 0.14 if q == 3 else 0.09
    t = np.linspace(eps, 2.0 * np.pi - eps, 72 if q == 3 else 96)
    r_maj, r_min = 1.45 * scale, 0.65 * scale
    cx = (r_maj + r_min * np.cos(q * t)) * np.cos(2.0 * t)
    cy = (r_maj + r_min * np.cos(q * t)) * np.sin(2.0 * t)
    mid = np.column_stack([-cy, cx * handed, r_min * np.sin(q * t) + z_height])

    y_crest = (r_maj + r_min) * handed * 1.05
    p_l1, p_l2 = np.array([mid[0, 0] - 0.5 * tail_len, y_crest, z_height]), np.array([mid[0, 0] - tail_len, 0.0, z_height])
    p_r1, p_r2 = np.array([mid[-1, 0] + 0.5 * tail_len, y_crest, z_height]), np.array([mid[-1, 0] + tail_len, 0.0, z_height])
    t0 = np.vstack([np.linspace(p_l2, p_l1, 8)[:-1], np.linspace(p_l1, mid[0], 8)[:-1]])
    t1 = np.vstack([np.linspace(mid[-1], p_r1, 8)[1:], np.linspace(p_r1, p_r2, 8)[1:]])
    return _resample_polyline(np.vstack([t0, mid, t1]), n_pts)


def make_overhand_curve(handed: int = 1, scale: float = 0.0075, z_height: float = 0.020, tail_len: float = 0.026, n_pts: int = 96) -> np.ndarray:
    return _build_torus_2_q_open(3, handed = handed, scale = scale, z_height = z_height, tail_len = tail_len, n_pts = n_pts)


def make_double_throw_curve(handed: int = 1, scale: float = 0.0080, z_height: float = 0.020, tail_len: float = 0.026, n_pts: int = 110) -> np.ndarray:
    return _build_torus_2_q_open(5, handed = handed, scale = scale, z_height = z_height, tail_len = tail_len, n_pts = n_pts)


def make_figure_eight_curve(scale: float = 0.007, z_height: float = 0.020, tail_len: float = 0.028, n_pts: int = 104) -> np.ndarray:
    t = np.linspace(0.18, 2.0 * np.pi - 0.18, 72)
    mid = np.column_stack([
        scale * (2.0 + np.cos(2.0 * t)) * np.cos(3.0 * t) * 0.65,
        scale * (2.0 + np.cos(2.0 * t)) * np.sin(3.0 * t) * 0.65,
        scale * np.sin(4.0 * t) * 0.65 + z_height,
    ])
    d0 = (mid[0] - mid[1]) / max(np.linalg.norm(mid[0] - mid[1]), 1e-9)
    d1 = (mid[-1] - mid[-2]) / max(np.linalg.norm(mid[-1] - mid[-2]), 1e-9)
    t0 = np.linspace(mid[0] + d0 * tail_len, mid[0], 16)[:-1]
    t1 = np.linspace(mid[-1], mid[-1] + d1 * tail_len, 16)[1:]
    return _resample_polyline(np.vstack([t0, mid, t1]), n_pts)


def make_connected_sum_knot(kind: str = 'square', scale: float = 0.0065, z_height: float = 0.020, n_pts: int = 140) -> np.ndarray:
    if kind == 'square':
        c1, c2 = make_overhand_curve(1, scale, z_height, 0.014, 68), make_overhand_curve(-1, scale, z_height, 0.014, 68)
    elif kind == 'granny':
        c1, c2 = make_overhand_curve(1, scale, z_height, 0.014, 68), make_overhand_curve(1, scale, z_height, 0.014, 68)
    elif kind == 'surgeons':
        c1, c2 = make_double_throw_curve(1, scale, z_height, 0.014, 80), make_overhand_curve(-1, scale, z_height, 0.014, 68)
    else:
        raise ValueError(f'unknown knot kind: {kind}')
    c1 = c1 - np.array([c1[-1, 0] + 0.004, 0.0, 0.0])
    c2 = c2 - np.array([c2[0, 0] - 0.004, 0.0, 0.0])
    bridge = np.linspace(c1[-1], c2[0], 5)[1:-1]
    t0 = np.linspace(c1[0] + np.array([-0.022, 0.0, 0.0]), c1[0], 10)[:-1]
    t1 = np.linspace(c2[-1], c2[-1] + np.array([+0.022, 0.0, 0.0]), 10)[1:]
    return _resample_polyline(np.vstack([t0, c1, bridge, c2, t1]), n_pts)


# closed-loop env-stepped knot-tying teacher

def collect_knot_tie_demo(
    env: SuturingEnv | None = None,
    *,
    seed: int = 0,
    handed: int = 1,
    randomize_scale: float = 0.0025,
    render_fn: Callable[[SutureSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 4,
) -> ClosedLoopDemo:
    env = env or SuturingEnv(task = 'knot_tying', target_knot = 'overhand', randomize_scale = randomize_scale, max_steps = 320)
    obs, last_info = env.reset(seed = seed)
    sim = env.sim

    q_l, q_r = env._driver_quat[0].copy(), env._driver_quat[1].copy()
    l_off = quat_rotate(q_l, np.array([0.0, 0.0, 0.012]))
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.012]))
    ltip = lambda p: p - l_off
    rtip = lambda p: p - r_off

    tip_r0 = sim.driver_state(1)['tip'].copy()
    p_r_wrap = rtip(tip_r0)
    bx, by, bz = float(tip_r0[0]), float(tip_r0[1]), float(tip_r0[2])
    ox0, o_r = bx + 0.022, 0.0115

    states, tactiles, actions, phase_ids, phases, frames, images = [], [], [], [], [], [], []
    done, is_success, step_idx = False, False, 0

    def step_to(p_l_tgt, j_l: float, p_r_tgt, j_r: float, pid: int, n: int):
        nonlocal obs, done, is_success, last_info, step_idx
        p_l0, p_r0 = env._driver_pos[0].copy(), env._driver_pos[1].copy()
        p_str = KNOT_TIE_PHASES[pid]
        for k in range(1, n + 1):
            if done:
                return
            a = k / n
            act = env.compute_relative_action((p_l0 * (1 - a) + p_l_tgt * a, q_l, j_l), (p_r0 * (1 - a) + p_r_tgt * a, q_r, j_r))
            states.append(obs['joint_state'].copy()); tactiles.append(obs['tactile'].copy())
            if 'images' in obs:
                images.append(obs['images'].copy())
            actions.append(act.copy()); phase_ids.append(pid); phases.append(p_str)
            obs, _r, term, trunc, last_info = env.step(act)
            if render_fn is not None and (step_idx % render_stride == 0):
                frames.append(render_fn(sim, [f'Teacher Seed {seed} | Step {step_idx:3d}', f'Phase {pid}: {p_str}', f'PeakWraps: {last_info["peak_wraps"]:+.2f} | Tunnels: {last_info["telemetry"]["tunnel_warnings"]}']))
            step_idx += 1
            if term or trunc:
                done, is_success = True, bool(last_info['is_success'])
                return

    step_to(ltip(np.array([ox0, by + o_r, bz - 0.004])), 0.0, p_r_wrap, 1.0, 0, 26)
    for k in range(1, 63):
        if done:
            break
        frac = k / 62.0
        th = handed * frac * (2.35 * np.pi)
        step_to(ltip(np.array([ox0 + 0.006 * frac, by + o_r * np.cos(th), bz + o_r * np.sin(th)])), 0.0, p_r_wrap, 1.0, 1, 1)

    p_l_snug = ltip(np.array([ox0 + 0.016, by + handed * 0.010, bz + 0.010]))
    step_to(p_l_snug, 0.0, p_r_wrap, 1.0, 1, 12)
    p_r_tail = rtip(sim.suture_positions()[env._tail_idx].copy())
    step_to(p_l_snug, 0.0, p_r_tail, 1.0, 2, 20)
    step_to(p_l_snug, 0.0, p_r_tail, 0.0, 3, 5)
    step_to(ltip(np.array([bx + 0.004, by + handed * 0.008, bz + 0.004])), 0.0, rtip(np.array([bx + 0.038, by, bz])), 0.0, 4, 40)

    p_l_cinch, p_r_cinch = ltip(np.array([bx - 0.048, by, bz])), rtip(np.array([bx + 0.054, by, bz]))
    step_to(p_l_cinch, 0.0, p_r_cinch, 0.0, 4, 58)
    step_to(p_l_cinch, 0.0, p_r_cinch, 0.0, 4, 3)
    step_to(p_l_cinch + np.array([0.0, 0.0, 0.012]), 1.0, p_r_cinch + np.array([0.0, 0.0, 0.012]), 1.0, 5, 28)

    kf = last_info.get('knot') or classify_knot(sim.suture_positions())
    return ClosedLoopDemo(
        states = np.asarray(states, dtype = np.float32), tactiles = np.asarray(tactiles, dtype = np.float32),
        actions = np.asarray(actions, dtype = np.float32), phase_ids = np.asarray(phase_ids, dtype = np.int64),
        phases = phases, is_success = is_success,
        metrics = {
            'seed': seed, 'steps': len(actions), 'is_success': is_success,
            'knot_type': kf.knot_type, 'alexander_det': kf.alexander_det,
            'knot_radius_mm': float(kf.knot_radius * 1000.0),
            'peak_wraps': float(last_info.get('peak_wraps', 0.0)),
            'tail_grasped': bool(last_info.get('tail_grasped', False)),
            'tunnel_warnings': int(last_info['telemetry']['tunnel_warnings']),
        },
        frames = frames,
        images = np.asarray(images, dtype = np.uint8) if images else None,
    )


# multi-wrap instrument tie & curved-needle tissue suturing demos (physics verification)

def run_bimanual_instrument_tie(
    num_wraps: int = 1,
    handed: int = 1,
    mu_s: float = 0.45,
    render_fn: Callable[[SutureSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> tuple[SutureSim, RolloutRecord]:
    cfg = SutureConfig(
        dt = 1.0 / 60.0, substeps = 36 if num_wraps >= 2 else 32, solver_iters = 4,
        gravity = (0.0, 0.0, -1.5), suture_radius = 0.00075 if num_wraps >= 2 else 0.00068,
        suture_total_mass = 0.0006, bend_stiffness = 7.0e-8, twist_stiffness = 6.0e-8,
        mu_s = mu_s, mu_d = mu_s * 0.85, floor_z = -0.012,
    )
    env = SuturingEnv(task = 'knot_tying', target_knot = 'overhand' if num_wraps == 1 else 'double_overhand', config = cfg, max_steps = 600, randomize_scale = 0.0)
    env.reset(seed = 0)
    sim = env.sim

    q_l, q_r = env._driver_quat[0].copy(), env._driver_quat[1].copy()
    ltip = lambda p: p - quat_rotate(q_l, np.array([0.0, 0.0, 0.012]))
    rtip = lambda p: p - quat_rotate(q_r, np.array([0.0, 0.0, 0.012]))
    p_r_wrap = rtip(np.array([-0.002, 0.0, 0.020]))

    states, tactiles, actions, phases, frames = [], [], [], [], []
    step_idx, max_wraps = 0, 0.0

    def advance(pl_t, jl: float, pr_t, jr: float, ph: str, n: int = 1):
        nonlocal step_idx, max_wraps
        pl0, pr0 = env._driver_pos[0].copy(), env._driver_pos[1].copy()
        for k in range(1, n + 1):
            a = k / n
            pl, pr = pl0 * (1 - a) + pl_t * a, pr0 * (1 - a) + pr_t * a
            act = env.compute_relative_action((pl, q_l, jl), (pr, q_r, jr))
            env.set_driver_world_target(0, pl, q_l, jl)
            env.set_driver_world_target(1, pr, q_r, jr)
            sim.step(1)
            obs = env._get_obs()
            states.append(obs['joint_state']); tactiles.append(obs['tactile']); actions.append(act); phases.append(ph)
            d1 = sim.driver_state(1)
            w_cnt = shaft_wrap_count(sim.suture_positions(), d1['pos'] + quat_rotate(d1['quat'], np.array([0.0, 0.0, -0.065])), d1['tip'])
            if abs(w_cnt) > abs(max_wraps):
                max_wraps = w_cnt
            if render_fn is not None and (step_idx % render_stride == 0):
                tel = sim.telemetry()
                frames.append(render_fn(sim, [f'Instrument Tie ({num_wraps}x)', f'Phase: {ph}', f'Step:{step_idx:3d} | Wraps:{w_cnt:+.2f} | Tunnels:{tel["tunnel_warnings"]}']))
            step_idx += 1

    o_r, ox0, bz = 0.0115, 0.020, 0.020
    advance(ltip(np.array([ox0, o_r, bz - 0.004])), 0.0, p_r_wrap, 1.0, 'position working end', 22)
    n_orb = int(48 * num_wraps + 14)
    for k in range(1, n_orb + 1):
        frac = k / n_orb
        th = handed * frac * (num_wraps * 2.0 * np.pi + 0.35 * np.pi)
        advance(ltip(np.array([ox0 + 0.006 * frac * num_wraps, o_r * np.cos(th), bz + o_r * np.sin(th)])), 0.0, p_r_wrap, 1.0, f'wrap {num_wraps}x')

    p_l_snug = ltip(np.array([ox0 + 0.016, handed * 0.010, bz + 0.010]))
    advance(p_l_snug, 0.0, p_r_wrap, 1.0, 'snug wraps', 12)
    p_r_tail = rtip(sim.suture_positions()[env._tail_idx].copy())
    advance(p_l_snug, 0.0, p_r_tail, 1.0, 'advance to tail', 22)
    sim.set_suture_pinned(env._tail_idx, False)
    advance(p_l_snug, 0.0, p_r_tail, 0.0, 'grasp tail', 8)
    sim.set_suture_pinned(env._bite_idx, False)

    advance(ltip(np.array([+0.002, handed * 0.008, 0.024])), 0.0, rtip(np.array([+0.036, 0.0, bz])), 0.0, 'draw tail through', 44)
    p_l_cinch, p_r_cinch = ltip(np.array([-0.050, 0.0, bz])), rtip(np.array([+0.052, 0.0, bz]))
    advance(p_l_cinch, 0.0, p_r_cinch, 0.0, 'cinch throw', 65)
    advance(p_l_cinch, 0.0, p_r_cinch, 0.0, 'set tension', 12)
    ka_cinched = classify_knot(sim.suture_positions())
    advance(p_l_cinch + np.array([0.0, 0.0, 0.012]), 1.0, p_r_cinch + np.array([0.0, 0.0, 0.012]), 1.0, 'release jaws', 24)
    ka_final = classify_knot(sim.suture_positions())
    return sim, RolloutRecord(states, tactiles, actions, phases, frames, {
        'max_wraps': float(max_wraps), 'knot_cinched': ka_cinched, 'knot_final': ka_final, 'telemetry': sim.telemetry(),
    })


def run_curved_needle_suture_demo(
    bad_sideways_tear: bool = False,
    render_fn: Callable[[SutureSim, list[str]], np.ndarray] | None = None,
    render_stride: int = 2,
) -> tuple[SutureSim, RolloutRecord]:
    cfg = SutureConfig(
        dt = 1.0 / 60.0, substeps = 25, solver_iters = 3, gravity = (0.0, 0.0, 0.0),
        suture_radius = 0.00055, suture_total_mass = 0.0030, mu_s = 0.45, mu_d = 0.36,
        tissue_young_modulus = 16000.0 if bad_sideways_tear else 4500.0,
        puncture_force = 0.35, tissue_tear_force = 1.0 if bad_sideways_tear else 3.5,
    )
    env = SuturingEnv(task = 'full_suture', config = cfg, max_steps = 400)
    env.reset(seed = 0)
    sim = env.sim

    R_n, ang_n = 0.009, 0.75 * np.pi
    q_xz = quat_from_axis_angle([1, 0, 0], -np.pi / 2.0)
    # overhead needle-driver frames (shafts exit up & anterior into -y/+z, clear of tissue)
    q_drv_r_base = quat_from_axis_angle([1, 0, 0], -np.deg2rad(135.0))
    q_drv_l_base = quat_from_axis_angle([1, 0, 0], -np.deg2rad(45.0))
    com_off = np.array([R_n * np.sin(0.5 * ang_n) / (0.5 * ang_n), 0.0, 0.0])
    center_arc = np.array([0.0, 0.0, 0.014])

    def needle_pose(roll_rad: float, shift: np.ndarray = np.zeros(3)):
        q = quat_mul(quat_from_axis_angle([0, 1, 0], roll_rad), q_xz)
        return center_arc + shift + quat_rotate(q, com_off), q

    def driver_r_quat(roll_rad: float):
        return quat_mul(quat_from_axis_angle([0, 1, 0], roll_rad), q_drv_r_base)

    def driver_l_quat(roll_rad: float):
        return quat_mul(quat_from_axis_angle([0, 1, 0], roll_rad), q_drv_l_base)

    loc_at = lambda frac: np.array([R_n * np.cos(0.5 * ang_n - frac * ang_n), R_n * np.sin(0.5 * ang_n - frac * ang_n), 0.0]) - com_off
    loc_g, loc_tip = loc_at(0.7), loc_at(0.15)

    sim.clear(); sim.apply_config(cfg)
    sim.init_wound_tissue(lip_width_x = 0.022, length_y = 0.032, height_z = 0.010, cleft_half_gap = 0.0025, nx = 4, ny = 4, nz = 2)
    gap_init = sim.wound_gap()

    p0, q0 = needle_pose(np.deg2rad(-70))
    qr0 = driver_r_quat(np.deg2rad(-70))
    sim.init_needle(p0, q0, radius = R_n, angle = ang_n, mass = 0.001, swage_to_suture = True)
    sw = sim.needle_arc_points(16)[-1]
    sim.init_suture(np.column_stack([np.linspace(sw[0], sw[0] + 0.075, 48), np.full(48, sw[1]), np.linspace(sw[2], sw[2] + 0.005, 48)]))

    q_l0, p_l0 = quat_from_axis_angle([1, 0, 0], -np.deg2rad(145.0)), np.array([-0.024, -0.014, 0.032])
    env._set_driver_immediate(1, p0 + quat_rotate(q0, loc_g) - quat_rotate(qr0, np.array([0.0, 0.0, 0.012])), qr0, 0.0)
    env._set_driver_immediate(0, p_l0, q_l0, 1.0)
    sim.attach_driver_needle(1, 0.7)

    states, tactiles, actions, phases, frames, tip_f, stress = [], [], [], [], [], [], []
    step_idx = 0

    def step_log(pl, ql, jl, pr, qr, jr, ph):
        nonlocal step_idx
        act = env.compute_relative_action((pl, ql, jl), (pr, qr, jr))
        env.set_driver_world_target(0, pl, ql, jl)
        env.set_driver_world_target(1, pr, qr, jr)
        sim.step(1)
        obs, tel = env._get_obs(), sim.telemetry()
        states.append(obs['joint_state']); tactiles.append(obs['tactile']); actions.append(act); phases.append(ph)
        tip_f.append(tel['tip_contact_force']); stress.append(tel['max_tissue_stress'])
        if render_fn is not None and (step_idx % render_stride == 0):
            frames.append(render_fn(sim, [f'Phase: {ph}', f'Punct:{tel["puncture_events"]} Exits:{tel["exit_events"]} Tears:{tel["tear_events"]}', f'Gap:{sim.wound_gap()*1000:.2f}mm']))
        step_idx += 1

    for roll_deg in np.linspace(-70.0, 95.0, 95):
        shift = np.array([0.0, 0.018 * ((roll_deg + 15.0) / 110.0), 0.0]) if (bad_sideways_tear and roll_deg > -15.0) else np.zeros(3)
        pt, qt = needle_pose(np.deg2rad(roll_deg), shift = shift)
        qrt = driver_r_quat(np.deg2rad(roll_deg))
        pr = pt + quat_rotate(qt, loc_g) - quat_rotate(qrt, np.array([0.0, 0.0, 0.012]))
        ph = 'sideways yank' if (bad_sideways_tear and roll_deg > -15) else ('drive right lip' if roll_deg < 10 else 'pierce left lip')
        step_log(p_l0, q_l0, 1.0, pr, qrt, 0.0, ph)

    if bad_sideways_tear:
        return sim, RolloutRecord(states, tactiles, actions, phases, frames, {
            'gap_initial': gap_init, 'gap_final': sim.wound_gap(),
            'peak_tip_force': float(max(tip_f)), 'peak_stress': float(max(stress)),
            'tip_force_trace': tip_f, 'stress_trace': stress, 'telemetry': sim.telemetry(),
        })

    p_cur, q_cur = needle_pose(np.deg2rad(95.0))
    ql_grab = driver_l_quat(np.deg2rad(95.0))
    pl_grab = p_cur + quat_rotate(q_cur, loc_tip) - quat_rotate(ql_grab, np.array([0.0, 0.0, 0.012]))
    for k in range(16):
        a = (k + 1) / 16.0
        step_log(p_l0 * (1 - a) + pl_grab * a, ql_grab, 1.0, env._driver_pos[1].copy(), env._driver_quat[1].copy(), 0.0, 'approach exiting tip')

    env.set_driver_world_target(1, env._driver_pos[1].copy(), env._driver_quat[1].copy(), 1.0)
    env._set_driver_immediate(0, pl_grab, ql_grab, 0.0)
    sim.attach_driver_needle(0, 0.15)
    step_log(pl_grab, ql_grab, 0.0, env._driver_pos[1].copy(), env._driver_quat[1].copy(), 1.0, 'handover needle')

    p_r_park = np.array([+0.032, -0.016, 0.032])
    for roll_deg in np.linspace(95.0, 210.0, 50):
        pt, qt = needle_pose(np.deg2rad(roll_deg))
        qlt = driver_l_quat(np.deg2rad(roll_deg))
        pl = pt + quat_rotate(qt, loc_tip) - quat_rotate(qlt, np.array([0.0, 0.0, 0.012]))
        step_log(pl, qlt, 0.0, env._driver_pos[1] * 0.90 + p_r_park * 0.10, env._driver_quat[1].copy(), 1.0, 'roll needle out')

    p_l_pull, q_l_pull = env._driver_pos[0].copy(), env._driver_quat[0].copy()
    for _ in range(32):
        p_l_pull = p_l_pull + np.array([-0.00055, 0.0, +0.00025])
        step_log(p_l_pull, q_l_pull, 0.0, env._driver_pos[1].copy(), env._driver_quat[1].copy(), 1.0, 'pull suture through')

    anc = sim.anchors()
    L_n = R_n * ang_n
    anc_active = anc[anc[:, 6] > 0.5]
    anchors_on_suture = int(np.sum((anc[:, 6] > 0.5) & (anc[:, 3] > L_n)))

    env.set_driver_world_target(0, p_l_pull, q_l_pull, 1.0)
    sp, seg_len = sim.suture_positions(), 0.075 / 47.0
    idx_l = max(2, int(np.floor((float(anc_active[:, 3].min()) - L_n) / seg_len)) - 8)
    idx_r = min(len(sp) - 2, int(np.ceil((float(anc_active[:, 3].max()) - L_n) / seg_len)) + 8)
    for idx in (0, idx_l, idx_r):
        sim.set_suture_pinned(idx, True)

    pL0, pR0 = sp[idx_l].copy(), sp[idx_r].copy()
    half_x = max(0.010, 0.5 * ((idx_r - idx_l) * seg_len - 0.025))
    pLc, pRc = np.array([+0.002, +0.001, 0.013]), np.array([-0.002, -0.001, 0.013])
    pLe, pRe = np.array([+half_x, +0.001, 0.0125]), np.array([-half_x, -0.001, 0.0125])
    for k in range(74):
        if k < 18:
            a = (k + 1) / 18.0
            pL, pR, ph = pL0 * (1 - a) + pLc * a, pR0 * (1 - a) + pRc * a, 'cross ends over wound'
        elif k < 56:
            a = (k - 17) / 38.0
            pL, pR, ph = pLc * (1 - a) + pLe * a, pRc * (1 - a) + pRe * a, 'approximate wound'
        else:
            pL, pR, ph = pLe, pRe, 'hold approximated'
        sim.set_suture_pos(idx_l, pL); sim.set_suture_pos(idx_r, pR)
        step_log(
            pL + np.array([0.0, 0.0, 0.003]) - quat_rotate(q_l0, np.array([0.0, 0.0, 0.012])), q_l0, 0.3,
            pR + np.array([0.0, 0.0, 0.003]) - quat_rotate(env._driver_quat[1], np.array([0.0, 0.0, 0.012])), env._driver_quat[1].copy(), 0.3, ph,
        )

    return sim, RolloutRecord(states, tactiles, actions, phases, frames, {
        'gap_initial': gap_init, 'gap_final': sim.wound_gap(),
        'anchors_on_suture': anchors_on_suture, 'total_active_anchors': int(len(anc_active)),
        'peak_tip_force': float(max(tip_f)), 'peak_stress': float(max(stress)),
        'tip_force_trace': tip_f, 'stress_trace': stress, 'telemetry': sim.telemetry(),
    })
