"""Verification suite for physically-based endoscopic optics & persistent tissue staining."""

from __future__ import annotations

import time
import numpy as np

from SRT_H.envs import (
    AppendectomyEnv,
    CholecystectomyEnv,
    InguinalHerniaEnv,
    OPTICS_CONFIG_PRESETS,
    OpticsConfig,
    SuturingEnv,
    TOOL_SCISSORS,
    VentralHerniaEnv,
    chole_expert_action,
)
from SRT_H.envs.cholecystectomy.render import default_chole_cameras, srt_chole_cameras
from SRT_H.envs.common.camera import SEG_ORGAN_0, SEG_ORGAN_1, SEG_TOOL_RIGHT
from SRT_H.envs.common.optics import configure_sim_optics
from SRT_H.envs.suturing.render import default_multiview_cameras


def test_1_coaxial_headlamp_shadows_and_metric_ssao():
    """Coaxial headlamp shadows and metric depth SSAO visibly ground jaws, needles, and crevices."""
    env = SuturingEnv(task = 'full_suture', arm_config = 'nominal', optics_config = 'raw', randomize_scale = 0.0)
    env.reset(seed = 12)
    env.sim.step(6)
    cam = default_multiview_cameras(env.sim, width = 160, height = 120)['endo_left']

    configure_sim_optics(env.sim, OPTICS_CONFIG_PRESETS['raw'])
    out_raw = env.sim.render_camera(cam, include_depth = True, include_seg = True, show_anchors = False, show_grid = True)
    rgb_raw, seg_raw = out_raw['rgb'], out_raw['seg']

    shadow_only = OpticsConfig(
        enabled = True, shadow_strength = 0.55, ssao_strength = 0.0,
        bloom_strength = 0.0, dof_strength = 0.0, scope_vignette = 0.0,
    )
    configure_sim_optics(env.sim, shadow_only)
    rgb_sh = env.sim.render_camera(cam, show_anchors = False, show_grid = True)

    ssao_only = OpticsConfig(
        enabled = True, shadow_strength = 0.0, ssao_strength = 0.45,
        bloom_strength = 0.0, dof_strength = 0.0, scope_vignette = 0.0,
    )
    configure_sim_optics(env.sim, ssao_only)
    rgb_ao = env.sim.render_camera(cam, show_anchors = False, show_grid = True)

    tissue_mask = (seg_raw == SEG_ORGAN_0) | (seg_raw == SEG_ORGAN_1)
    assert np.sum(tissue_mask) > 500
    luma_raw = rgb_raw[tissue_mask].mean(axis = -1)
    luma_sh = rgb_sh[tissue_mask].mean(axis = -1)
    luma_ao = rgb_ao[tissue_mask].mean(axis = -1)

    sh_drop = luma_raw - luma_sh
    assert float(np.percentile(sh_drop, 99)) > 6.0, f'cast shadow too weak: p99={np.percentile(sh_drop, 99):.2f}'
    assert float(np.max(sh_drop)) > 18.0, f'peak needle shadow too weak: max={np.max(sh_drop):.2f}'
    assert float(luma_sh.mean()) < float(luma_raw.mean())

    ao_drop = luma_raw - luma_ao
    assert float(np.percentile(ao_drop, 95)) > 8.0, f'metric SSAO too weak: p95={np.percentile(ao_drop, 95):.2f}'
    assert float(luma_ao.mean()) < float(luma_raw.mean())

    env_c = CholecystectomyEnv(arm_config = 'nominal', optics_config = 'raw', randomize_scale = 0.0)
    env_c.reset(seed = 42)
    for _ in range(90):
        act, tool = chole_expert_action(env_c)
        env_c.step(act, right_tool = tool)
    cam_w = srt_chole_cameras(env_c.sim, width = 160, height = 120)['wrist_right']
    configure_sim_optics(env_c.sim, OPTICS_CONFIG_PRESETS['raw'])
    out_wr = env_c.sim.render_camera(cam_w, include_seg = True)
    configure_sim_optics(env_c.sim, shadow_only)
    rgb_wsh = env_c.sim.render_camera(cam_w)
    liv_mask = out_wr['seg'] == SEG_ORGAN_0
    w_drop = out_wr['rgb'][liv_mask].mean(axis = -1) - rgb_wsh[liv_mask].mean(axis = -1)
    assert float(np.percentile(w_drop, 95)) > 12.0, f'wrist jaw shadow too weak: p95={np.percentile(w_drop, 95):.2f}'


def test_2_wet_bloom_barrel_distortion_aligned_seg_and_cmos_noise():
    """Bloom, Brown-Conrady barrel distortion (stronger on wrist cam), aligned depth/seg, and CMOS noise."""
    env = CholecystectomyEnv(arm_config = 'nominal', optics_config = 'raw', randomize_scale = 0.0)
    env.reset(seed = 42)
    for _ in range(40):
        act, tool = chole_expert_action(env)
        env.step(act, right_tool = tool)

    cam_scope = default_chole_cameras(env.sim, width = 128, height = 96)['endo_main']
    cam_wrist = srt_chole_cameras(env.sim, width = 128, height = 96)['wrist_right']

    configure_sim_optics(env.sim, OPTICS_CONFIG_PRESETS['raw'])
    raw_s = env.sim.render_camera(cam_scope)
    bloom_only = OpticsConfig(
        enabled = True, shadow_strength = 0.0, ssao_strength = 0.0,
        bloom_strength = 0.45, bloom_thresh = 165.0, dof_strength = 0.0, scope_vignette = 0.0,
    )
    configure_sim_optics(env.sim, bloom_only)
    bloom_s = env.sim.render_camera(cam_scope)
    assert float(bloom_s.mean()) > float(raw_s.mean()) + 0.25

    barrel_cfg = OpticsConfig(
        enabled = True, shadow_strength = 0.0, ssao_strength = 0.0,
        bloom_strength = 0.0, dof_strength = 0.0, scope_vignette = 0.0,
        barrel_k1_scope = -0.16, barrel_k1_wrist = -0.26, barrel_k2 = 0.02, chroma_ab = 0.006,
    )
    configure_sim_optics(env.sim, barrel_cfg, np.random.default_rng(1))
    out_w = env.sim.render_camera(cam_wrist, include_depth = True, include_seg = True)
    rgb_w, dep_w, seg_w = out_w['rgb'], out_w['depth'], out_w['seg']
    configure_sim_optics(env.sim, OPTICS_CONFIG_PRESETS['raw'])
    seg_raw_w = env.sim.render_camera(cam_wrist, include_seg = True)['seg']

    corner_luma = float(rgb_w[0, 0].mean() + rgb_w[0, -1].mean() + rgb_w[-1, 0].mean() + rgb_w[-1, -1].mean()) / 4.0
    assert corner_luma < 5.0, f'expected dark barrel bezel corner, got luma={corner_luma:.2f}'
    assert int(seg_w[0, 0]) == 0
    assert float(dep_w[0, 0]) > 1e6
    assert np.sum(seg_w == SEG_TOOL_RIGHT) > 100
    assert not np.array_equal(seg_w, seg_raw_w)

    configure_sim_optics(env.sim, OPTICS_CONFIG_PRESETS['dvrk'], np.random.default_rng(99))
    f1 = env.sim.render_camera(cam_scope)
    f2 = env.sim.render_camera(cam_scope)
    assert not np.array_equal(f1, f2), 'expected temporal CMOS noise + AE evolution between frames'

    configure_sim_optics(env.sim, OPTICS_CONFIG_PRESETS['dvrk'], np.random.default_rng(99))
    f1_rep = env.sim.render_camera(cam_scope)
    assert np.array_equal(f1, f1_rep), 'dVRK optics pipeline must be bit-exact deterministic after reset'


def test_3_persistent_surface_blood_and_bile_staining():
    """Unsafe arterial/duct cuts deposit persistent glossy wet blood & bile stains onto FEM organs."""
    env = CholecystectomyEnv(arm_config = 'nominal', optics_config = 'clinical', randomize_scale = 0.0)
    env.reset(seed = 7)
    for _ in range(45):
        act, tool = chole_expert_action(env)
        env.step(act, right_tool = tool)

    cam = default_chole_cameras(env.sim, width = 160, height = 120)['endo_main']
    out_clean = env.sim.render_camera(cam, include_seg = True)
    rgb_clean, seg_clean = out_clean['rgb'].copy(), out_clean['seg'].copy()

    art = env.sim.vessel_state(2)['pos'][7]
    duct = env.sim.vessel_state(1)['pos'][7]
    q_cut = env.sim.instrument_state(1)['quat']
    env.sim.set_instrument_instant(1, art - np.array([0.0, 0.008, 0.010]), q_cut, 1.0, TOOL_SCISSORS)
    env.sim.step(2)
    env.sim.set_instrument_target(1, art - np.array([0.0, 0.005, 0.008]), q_cut, 0.0, TOOL_SCISSORS)
    env.sim.step(14)
    env.sim.set_instrument_instant(1, duct - np.array([0.0, 0.008, 0.010]), q_cut, 1.0, TOOL_SCISSORS)
    env.sim.step(2)
    env.sim.set_instrument_target(1, duct - np.array([0.0, 0.005, 0.008]), q_cut, 0.0, TOOL_SCISSORS)
    env.sim.step(20)
    env.sim.set_instrument_target(1, art + np.array([-0.025, -0.028, 0.012]), q_cut, 1.0, TOOL_SCISSORS)
    env.sim.step(130)

    out_stained = env.sim.render_camera(cam, include_seg = True)
    organ_mask = (out_stained['seg'] == SEG_ORGAN_0) & (seg_clean == SEG_ORGAN_0)
    assert np.sum(organ_mask) > 800
    diff = np.abs(out_stained['rgb'][organ_mask].astype(np.float32) - rgb_clean[organ_mask].astype(np.float32)).mean(axis = -1)
    assert float(np.percentile(diff, 95)) > 14.0, (
        f'persistent surface stain should visibly alter liver/organ pixels, p95 diff={np.percentile(diff, 95):.2f}'
    )


def test_4_dvrk_optics_determinism_and_fps():
    """All 5 envs are bit-exact deterministic under full dVRK optics and maintain high CPU FPS."""
    for env_cls, kwargs in [
        (CholecystectomyEnv, {}),
        (AppendectomyEnv, {}),
        (InguinalHerniaEnv, {}),
        (VentralHerniaEnv, {}),
        (SuturingEnv, {'task': 'knot_tying'}),
    ]:
        e1 = env_cls(obs_mode = 'pixels', obs_image_size = (64, 64), arm_config = 'dvrk', **kwargs)
        e2 = env_cls(obs_mode = 'pixels', obs_image_size = (64, 64), arm_config = 'dvrk', **kwargs)
        o1, _ = e1.reset(seed = 23)
        o2, _ = e2.reset(seed = 23)
        rng = np.random.default_rng(101)
        for _ in range(5):
            act = rng.uniform(-0.3, 0.3, size = (20,)).astype(np.float32)
            o1, _, _, _, _ = e1.step(act)
            o2, _, _, _, _ = e2.step(act)
        for k in ('images', 'joint_state', 'tactile'):
            assert np.array_equal(o1[k], o2[k]), f'{env_cls.__name__}: determinism mismatch on `{k}`'

    env_p = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (64, 64), arm_config = 'dvrk')
    env_p.reset(seed = 1)
    zero_act = np.zeros(20, dtype = np.float32)
    for _ in range(5):
        env_p.step(zero_act)
    n_steps = 60
    t0 = time.perf_counter()
    for _ in range(n_steps):
        env_p.step(zero_act)
    fps_4cam = n_steps / (time.perf_counter() - t0)
    print(f'[Optics+OrganicCavity dVRK 4-cam 64x64] {fps_4cam:.1f} FPS')
    assert fps_4cam >= 100.0, f'4-cam dVRK pixel FPS too slow: {fps_4cam:.1f}'
