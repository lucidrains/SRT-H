"""Decisive physics & integration tests for NeDO continuum hernia cloth (`mujoco_warp.mps.FlexNeDOEngine`)."""

import numpy as np
import pytest

from SRT_H.envs import (
    HERNIA_PHASE_TO_RIGHT_TOOL,
    InguinalHerniaEnv,
    VENTRAL_PHASE_TO_RIGHT_TOOL,
    VentralHerniaEnv,
    collect_ventral_demo,
    hernia_expert_action,
    nedo_available,
    resolve_cloth_backend,
    ventral_expert_action,
)


pytestmark = pytest.mark.skipif(
    not nedo_available(),
    reason = 'mujoco_warp_lucidrains_fork[mlx] (FlexNeDOEngine + MLX) not installed',
)


def _edge_strain_stats(pos: np.ndarray, rest: np.ndarray, nx: int, ny: int) -> tuple[float, float]:
    stride = nx + 1
    errs = []
    for iv in range(ny + 1):
        for iu in range(nx):
            i0, i1 = iv * stride + iu, iv * stride + iu + 1
            l0 = float(np.linalg.norm(rest[i1] - rest[i0]))
            l1 = float(np.linalg.norm(pos[i1] - pos[i0]))
            errs.append(abs(l1 - l0) / max(l0, 1e-9))
    for iv in range(ny):
        for iu in range(nx + 1):
            i0, i1 = iv * stride + iu, (iv + 1) * stride + iu
            l0 = float(np.linalg.norm(rest[i1] - rest[i0]))
            l1 = float(np.linalg.norm(pos[i1] - pos[i0]))
            errs.append(abs(l1 - l0) / max(l0, 1e-9))
    arr = np.asarray(errs, dtype = np.float64)
    return float(np.mean(arr)), float(np.percentile(arr, 95))


def test_nedo_backend_resolution_and_upgraded_cloth_meshes():
    assert resolve_cloth_backend('auto') == 'nedo'
    assert resolve_cloth_backend('nedo') == 'nedo'
    assert resolve_cloth_backend('xpbd') == 'xpbd'
    with pytest.raises(ValueError):
        resolve_cloth_backend('invalid_solver')

    env_tapp = InguinalHerniaEnv(randomize_scale = 0.0)
    env_tapp.reset(seed = 0)
    assert env_tapp.sim.cloth_backend == 'nedo'
    assert env_tapp.sim.telemetry()['cloth_backend'] == 'nedo'
    perit = env_tapp.sim.cloth_mesh(0)
    mesh = env_tapp.sim.cloth_mesh(1)
    assert (perit['nx'], perit['ny']) == (8, 5)
    assert (mesh['nx'], mesh['ny']) == (10, 6)

    env_ipom = VentralHerniaEnv(randomize_scale = 0.0)
    env_ipom.reset(seed = 0)
    assert env_ipom.sim.cloth_backend == 'nedo'
    assert env_ipom.sim.telemetry()['cloth_backend'] == 'nedo'
    vmesh = env_ipom.sim.cloth_mesh()
    assert (vmesh['nx'], vmesh['ny']) == (10, 7)

    # Explicit XPBD fallback retains legacy compact grids
    env_xpbd = InguinalHerniaEnv(randomize_scale = 0.0, cloth_backend = 'xpbd')
    env_xpbd.reset(seed = 0)
    assert env_xpbd.sim.cloth_backend == 'xpbd'
    assert (env_xpbd.sim.cloth_mesh(1)['nx'], env_xpbd.sim.cloth_mesh(1)['ny']) == (8, 5)


def test_nedo_zero_penetration_membrane_strain_and_reaction_forces():
    """Verify penetration-free wall contact, bounded Neo-Hookean membrane strain, and
    Newton's 3rd-law reaction forces reaching dVRK instrument F/T wrenches in both hernia envs."""
    # 1. Inguinal TAPP bimanual unfurling & tacking
    env_i = InguinalHerniaEnv(randomize_scale = 0.0, max_steps = 320, cloth_backend = 'nedo')
    env_i.reset(seed = 0)
    rest_i = np.asarray(env_i.sim._core.get_cloth_topology(env_i.sim._handle, 1)[0], dtype = np.float64).reshape(-1, 3)

    max_mesh_arm_f = 0.0
    min_wall_clear_mm = 1e9
    saw_bimanual_tactile = False
    for _ in range(320):
        act, ph = hernia_expert_action(env_i)
        _, _, term, trunc, info = env_i.step(act, right_tool = HERNIA_PHASE_TO_RIGHT_TOOL[ph])
        t = info['telemetry']
        nm = env_i.sim.nedo_cloth_metrics()
        if t['left_grasp_target'] == 3 or t['right_grasp_target'] == 3:
            min_wall_clear_mm = min(min_wall_clear_mm, nm['mesh_min_wall_dist_mm'])
            f0, f1 = nm['mesh_arm_forces']
            max_mesh_arm_f = max(max_mesh_arm_f, float(np.linalg.norm(f0)), float(np.linalg.norm(f1)))
            if t['left_grasp_target'] == 3 and t['right_grasp_target'] == 3:
                d0_f = float(np.linalg.norm(env_i.sim.instrument_state(0)['force']))
                d1_f = float(np.linalg.norm(env_i.sim.instrument_state(1)['force']))
                if d0_f > 0.02 and d1_f > 0.02:
                    saw_bimanual_tactile = True
        if term or trunc:
            break

    assert info['is_success'], f'TAPP NeDO failed: {info["telemetry"]}'
    assert min_wall_clear_mm >= 0.0, f'wall penetration detected: {min_wall_clear_mm:.3f} mm'
    assert max_mesh_arm_f > 0.05, f'expected real Newton 3rd-law cloth reaction force, got {max_mesh_arm_f:.4f} N'
    assert saw_bimanual_tactile, 'expected simultaneous non-zero tactile forces during bimanual NeDO mesh unfurling'
    cm_i = env_i.sim.cloth_mesh(1)
    assert np.all(np.isfinite(cm_i['pos']))
    mean_s_i, p95_s_i = _edge_strain_stats(cm_i['pos'], rest_i, cm_i['nx'], cm_i['ny'])
    assert mean_s_i < 0.05 and p95_s_i < 0.15, f'excessive TAPP membrane strain: mean={mean_s_i:.3f}, p95={p95_s_i:.3f}'

    # 2. Ventral IPOM-Plus bimanual unfurling & double-crown tacking
    env_v = VentralHerniaEnv(randomize_scale = 0.0, max_steps = 320, cloth_backend = 'nedo')
    env_v.reset(seed = 0)
    rest_v = np.asarray(env_v.sim._core.get_cloth_topology(env_v.sim._handle)[0], dtype = np.float64).reshape(-1, 3)

    max_v_force = 0.0
    min_v_wall_mm = 1e9
    for _ in range(320):
        act, ph = ventral_expert_action(env_v)
        _, _, term, trunc, info = env_v.step(act, right_tool = VENTRAL_PHASE_TO_RIGHT_TOOL[ph])
        t = info['telemetry']
        if t['left_grasp_target'] == 2 or t['right_grasp_target'] == 2 or t['inner_tacks'] > 0:
            nm = env_v.sim.nedo_cloth_metrics()
            min_v_wall_mm = min(min_v_wall_mm, nm['mesh_min_wall_dist_mm'])
            f0, f1 = nm['mesh_arm_forces']
            max_v_force = max(max_v_force, float(np.linalg.norm(f0)), float(np.linalg.norm(f1)))
        if term or trunc:
            break

    assert info['is_success'], f'IPOM-Plus NeDO failed: {info["telemetry"]}'
    assert min_v_wall_mm >= 0.0, f'ventral wall penetration detected: {min_v_wall_mm:.3f} mm'
    assert max_v_force > 0.05, f'expected real ventral NeDO cloth reaction force, got {max_v_force:.4f} N'
    cm_v = env_v.sim.cloth_mesh()
    assert np.all(np.isfinite(cm_v['pos']))
    mean_s_v, p95_s_v = _edge_strain_stats(cm_v['pos'], rest_v, cm_v['nx'], cm_v['ny'])
    assert mean_s_v < 0.05 and p95_s_v < 0.15, f'excessive IPOM-Plus membrane strain: mean={mean_s_v:.3f}, p95={p95_s_v:.3f}'


def test_nedo_exact_determinism_both_hernia_envs():
    """Verify bit-for-bit identical rollouts under NeDO across fresh instances."""
    def run_tapp():
        e = InguinalHerniaEnv(randomize_scale = 0.0020, cloth_backend = 'nedo', max_steps = 40)
        e.reset(seed = 3)
        for _ in range(25):
            act, ph = hernia_expert_action(e)
            obs, _, _, _, _ = e.step(act, right_tool = HERNIA_PHASE_TO_RIGHT_TOOL[ph])
        return obs['joint_state'], obs['tactile'], e.sim.cloth_mesh(0)['pos']

    j1, t1, p1 = run_tapp()
    j2, t2, p2 = run_tapp()
    assert np.array_equal(j1, j2) and np.array_equal(t1, t2) and np.array_equal(p1, p2)

    d1 = collect_ventral_demo(VentralHerniaEnv(randomize_scale = 0.0020, cloth_backend = 'nedo', max_steps = 300), seed = 1, randomize_scale = 0.0020)
    d2 = collect_ventral_demo(VentralHerniaEnv(randomize_scale = 0.0020, cloth_backend = 'nedo', max_steps = 300), seed = 1, randomize_scale = 0.0020)
    assert d1.is_success and d2.is_success
    assert np.array_equal(d1.states, d2.states) and np.array_equal(d1.tactiles, d2.tactiles)
