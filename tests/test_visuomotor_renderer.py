"""Tests for the native Nim Z-buffered multi-view renderer and visuomotor SRT-H pipeline.

Verifies across CholecystectomyEnv, AppendectomyEnv, and SuturingEnv:
  1. True per-pixel Z-buffer depth occlusion (front vs. behind organ) & metric depth accuracy
  2. Stereo endoscope parallax, wrist camera tracking, and bit-exact rendering determinism
  3. Visual visibility of clips, blood/bile droplets, cautery smoke, Endobag, needle, and suture
  4. Non-privileged `obs_mode='pixels'` (pure proprioception + physical F/T sensors + 4-cam RGB)
  5. High native rendering throughput (>100 FPS for 4-cam 64x64 SRT rig)
  6. End-to-end visuomotor hierarchical SRT training (gradients through vision encoders + MOSS)
     and closed-loop pixel+tactile rollout with zero privileged oracle state
"""

from __future__ import annotations

import time

import numpy as np
import torch
from einops import rearrange
from torch import nn

from SRT_H.SRT_H import EfficientNetImageModel
from SRT_H.envs import (
    APPEND_CORRECTIVE_COMMANDS,
    APPEND_PHASES,
    CHOLE_CORRECTIVE_COMMANDS,
    CHOLE_PHASES,
    HERNIA_CORRECTIVE_COMMANDS,
    HERNIA_PHASES,
    HERNIA_PHASE_TO_RIGHT_TOOL,
    KNOT_TIE_PHASES,
    TOOL_DISSECTOR,
    VENTRAL_CORRECTIVE_COMMANDS,
    VENTRAL_PHASES,
    VENTRAL_PHASE_TO_RIGHT_TOOL,
    collect_append_demo,
    collect_chole_demo,
    collect_hernia_demo,
    collect_knot_tie_demo,
    collect_ventral_demo,
    hernia_expert_action,
    make_env,
    run_unsafe_cut_demo,
    run_unsafe_hernia_demo,
    run_unsafe_ventral_demo,
    ventral_expert_action,
)
from SRT_H.envs.appendectomy.engine import TOOL_CAUTERY as APPEND_TOOL_CAUTERY
from SRT_H.envs.appendectomy.env import PHASE_TO_RIGHT_TOOL as APPEND_PHASE_TO_RIGHT_TOOL
from SRT_H.envs.appendectomy.eval_srt import run_append_rollout
from SRT_H.envs.appendectomy.teachers import append_expert_action
from SRT_H.envs.cholecystectomy.eval_srt import run_chole_rollout
from SRT_H.envs.common import (
    SEG_BAG_OR_NEEDLE,
    SEG_BILE_ENTERIC,
    SEG_BLOOD,
    SEG_FASTENER,
    SEG_MEMBRANE,
    SEG_MESH,
    SEG_NERVE,
    SEG_ORGAN_0,
    SEG_ORGAN_1,
    SEG_ORGAN_2,
    SEG_SMOKE,
    SEG_SUTURE,
    SEG_TOOL_LEFT,
    SEG_TOOL_RIGHT,
    SEG_VESSEL_0,
    SEG_VESSEL_1,
    SEG_VESSEL_2,
    SRT_CAMERA_NAMES,
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    evaluate_hlp_accuracy,
    images_to_video_tensor,
    quat_rotate,
    run_state_to_vision_distillation,
    train_srt_policy,
    vessel_jaw_quat,
)
from SRT_H.envs.inguinal_hernia.eval_srt import run_hernia_rollout
from SRT_H.envs.ventral_hernia.eval_srt import run_ventral_rollout
from SRT_H.envs.suturing.eval_srt import CORRECTIVE_COMMANDS as SUTURE_CORR, run_closed_loop_rollout


def test_1_zbuffer_depth_occlusion_stereo_and_determinism():
    """Verify true per-pixel Z-buffer occlusion, stereo parallax, and bit-exact determinism."""
    env1 = make_env(
        'cholecystectomy', randomize_scale = 0.0,
        obs_mode = 'pixels', obs_image_size = (96, 96),
        include_depth = True, include_seg = True,
    )
    env2 = make_env(
        'cholecystectomy', randomize_scale = 0.0,
        obs_mode = 'pixels', obs_image_size = (96, 96),
        include_depth = True, include_seg = True,
    )
    obs1, _ = env1.reset(seed = 0)
    obs2, _ = env2.reset(seed = 0)

    # Bit-exact determinism for pixels, depth, segmentation, proprio, and physical tactile
    for k in ('joint_state', 'tactile', 'images', 'depth', 'segmentation'):
        assert np.array_equal(obs1[k], obs2[k]), f'non-deterministic {k}'

    assert obs1['joint_state'].shape == (25,)
    assert obs1['tactile'].shape == (18,)
    assert obs1['images'].shape == (4, 96, 96, 3) and obs1['images'].dtype == np.uint8
    assert obs1['depth'].shape == (4, 96, 96) and obs1['depth'].dtype == np.float32
    assert obs1['segmentation'].shape == (4, 96, 96) and obs1['segmentation'].dtype == np.uint8

    # Stereo baseline produces genuine left/right disparity
    assert not np.array_equal(obs1['images'][0], obs1['images'][1])
    mean_stereo_diff = float(np.abs(obs1['images'][0].astype(np.float32) - obs1['images'][1].astype(np.float32)).mean())
    assert mean_stereo_diff > 1.0

    # True Z-buffer occlusion: place right tool tip directly in front vs. directly behind gallbladder
    from SRT_H.envs.common import project_points

    cam = env1._all_cameras(128, 128)['endo_main']
    gb_com, _ = env1.sim.gb_com_and_neck()
    q_r = env1._inst_quat[1].copy()
    r_tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))

    # Tool tip in FRONT of gallbladder (toward camera at y = -0.095)
    tip_front = gb_com + np.array([0.0, -0.014, 0.0])
    env1.sim.set_instrument_instant(1, tip_front - r_tip_off, q_r, 0.05, TOOL_DISSECTOR)
    front_buf = env1.sim.render_camera(cam, include_depth = True, include_seg = True)
    uf, vf, _, _ = project_points(tip_front[None, :], cam)
    px_f, py_f = int(round(uf[0])), int(round(vf[0]))
    front_gb_px = int(np.sum(front_buf['seg'] == SEG_ORGAN_1))
    front_gb_depth = float(np.median(front_buf['depth'][front_buf['seg'] == SEG_ORGAN_1]))
    front_tip_depth = float(front_buf['depth'][py_f, px_f])
    assert int(front_buf['seg'][py_f, px_f]) == SEG_TOOL_RIGHT
    assert 0.02 < front_tip_depth < front_gb_depth < 0.25

    # Tool tip BEHIND gallbladder (further in +y behind gallbladder/liver)
    tip_back = gb_com + np.array([0.0, +0.020, 0.0])
    env1.sim.set_instrument_instant(1, tip_back - r_tip_off, q_r, 0.05, TOOL_DISSECTOR)
    back_buf = env1.sim.render_camera(cam, include_depth = True, include_seg = True)
    ub, vb, _, _ = project_points(tip_back[None, :], cam)
    px_b, py_b = int(round(ub[0])), int(round(vb[0]))
    back_gb_px = int(np.sum(back_buf['seg'] == SEG_ORGAN_1))
    assert int(back_buf['seg'][py_b, px_b]) == SEG_ORGAN_1, 'gallbladder must occlude tool tip behind it'
    assert back_gb_px > front_gb_px, f'gallbladder should have more visible pixels when tool is behind ({back_gb_px} vs {front_gb_px})'


def test_2_surgical_semantics_visible_across_all_three_envs():
    """Verify organs, vessels, blood/bile, cautery smoke, Endobag, needle, and suture render cleanly."""
    # 1. Cholecystectomy: clean anatomy shows all organs & vessels; unsafe cut floods pool with blood + bile
    env_c = make_env('cholecystectomy')
    env_c.reset(seed = 0)
    cam_c = env_c._all_cameras(160, 120)['endo_main']
    buf_c0 = env_c.sim.render_camera(cam_c, include_depth = True, include_seg = True)
    segs_c0 = set(np.unique(buf_c0['seg']).tolist())
    assert {SEG_ORGAN_0, SEG_ORGAN_1, SEG_VESSEL_1, SEG_VESSEL_2, SEG_TOOL_LEFT, SEG_TOOL_RIGHT}.issubset(segs_c0)
    sim_bad, _ = run_unsafe_cut_demo(cut_artery = True, cut_duct = True, seed = 0)
    buf_c = sim_bad.render_camera(cam_c, include_depth = True, include_seg = True)
    segs_c = set(np.unique(buf_c['seg']).tolist())
    assert {SEG_ORGAN_0, SEG_ORGAN_1, SEG_TOOL_LEFT, SEG_TOOL_RIGHT, SEG_BLOOD, SEG_BILE_ENTERIC}.issubset(segs_c)

    # 2. Appendectomy: Endobag + active bipolar cautery smoke + non-privileged pixels mode
    env_a = make_env(
        'appendectomy', randomize_scale = 0.0,
        obs_mode = 'pixels', obs_image_size = (84, 84),
        include_depth = True, include_seg = True,
    )
    obs_a, _ = env_a.reset(seed = 0)
    assert obs_a['joint_state'].shape == (25,)
    assert obs_a['tactile'].shape == (18,)
    assert obs_a['images'].shape == (4, 84, 84, 3)
    segs_a0 = set(np.unique(obs_a['segmentation'][0]).tolist())
    assert {SEG_ORGAN_0, SEG_ORGAN_1, SEG_BAG_OR_NEEDLE, SEG_VESSEL_1, SEG_VESSEL_2}.issubset(segs_a0)

    # Trigger bipolar RF cautery directly on appendiceal artery -> visible smoke + RF glow
    q_al = vessel_jaw_quat(env_a.sim.vessel_state(2)['pos'], 6)
    fwd = quat_rotate(q_al, np.array([0.0, 0.0, 1.0]))
    tgt = env_a.sim.vessel_state(2)['pos'][6].copy()
    env_a.sim.set_instrument_instant(1, tgt - fwd * 0.0085, q_al, 1.0, APPEND_TOOL_CAUTERY)
    env_a._inst_pos[1] = env_a.sim.instrument_state(1)['pos'].copy()
    env_a._inst_quat[1] = q_al.copy()
    act_close = env_a.compute_relative_action((env_a._inst_pos[0], env_a._inst_quat[0], 1.0), (env_a._inst_pos[1], q_al, 0.0))
    for _ in range(10):
        obs_a, _, _, _, _ = env_a.step(act_close, right_tool = APPEND_TOOL_CAUTERY)
    assert np.any(obs_a['segmentation'] == SEG_SMOKE), 'cautery smoke plumes should render visibly'

    # 3. Suturing: needle + Cosserat suture + wound lips + both drivers in pixel mode
    env_s = make_env(
        'suturing', task = 'full_suture',
        obs_mode = 'pixels', obs_image_size = (84, 84),
        include_depth = True, include_seg = True,
    )
    obs_s, _ = env_s.reset(seed = 0)
    assert obs_s['joint_state'].shape == (20,)
    assert obs_s['tactile'].shape == (18,)
    assert obs_s['images'].shape == (4, 84, 84, 3)
    segs_s = set(np.unique(obs_s['segmentation'][0]).tolist())
    assert {SEG_ORGAN_0, SEG_ORGAN_1, SEG_BAG_OR_NEEDLE, SEG_SUTURE, SEG_TOOL_LEFT, SEG_TOOL_RIGHT}.issubset(segs_s)

    # 4. Inguinal Hernia (TAPP): abdominal wall, Cooper's ligament, porous mesh, translucent peritoneum,
    #    neurovascular landmarks + inguinal nerves, and unsafe Triangle of Doom blood droplets + helical tacks
    env_h = make_env(
        'inguinal_hernia', randomize_scale = 0.0,
        obs_mode = 'pixels', obs_image_size = (84, 84),
        include_depth = True, include_seg = True,
    )
    obs_h, _ = env_h.reset(seed = 0)
    assert obs_h['joint_state'].shape == (24,)
    assert obs_h['tactile'].shape == (18,)
    assert obs_h['images'].shape == (4, 84, 84, 3)
    segs_h = set(np.unique(obs_h['segmentation'][0]).tolist())
    assert {SEG_ORGAN_0, SEG_MESH, SEG_MEMBRANE, SEG_TOOL_LEFT, SEG_TOOL_RIGHT}.issubset(segs_h)

    sim_hb, _ = run_unsafe_hernia_demo(seed = 0)
    cam_h = env_h._all_cameras(160, 120)['endo_main']
    buf_h = sim_hb.render_camera(cam_h, include_depth = True, include_seg = True)
    segs_hb = set(np.unique(buf_h['seg']).tolist())
    assert {SEG_ORGAN_0, SEG_ORGAN_1, SEG_ORGAN_2, SEG_VESSEL_0, SEG_VESSEL_1, SEG_VESSEL_2, SEG_NERVE, SEG_MESH, SEG_BLOOD, SEG_FASTENER}.issubset(segs_hb)

    # 5. Ventral Hernia (IPOM-Plus): abdominal wall, adherent small bowel & omentum, bilateral epigastrics,
    #    composite mesh, enterotomy enteric leak + arterial epigastric bleed + helical tacks
    env_v = make_env(
        'ventral_hernia', randomize_scale = 0.0,
        obs_mode = 'pixels', obs_image_size = (84, 84),
        include_depth = True, include_seg = True,
    )
    obs_v, _ = env_v.reset(seed = 0)
    assert obs_v['joint_state'].shape == (25,)
    assert obs_v['tactile'].shape == (18,)
    assert obs_v['images'].shape == (4, 84, 84, 3)
    segs_v = set(np.unique(obs_v['segmentation'][0]).tolist())
    assert {SEG_ORGAN_0, SEG_ORGAN_1, SEG_ORGAN_2, SEG_VESSEL_1, SEG_MESH, SEG_TOOL_LEFT, SEG_TOOL_RIGHT}.issubset(segs_v)

    sim_vb, _ = run_unsafe_ventral_demo(seed = 0)
    cam_v = env_v._all_cameras(160, 120)['endo_main']
    buf_v = sim_vb.render_camera(cam_v, include_depth = True, include_seg = True)
    segs_vb = set(np.unique(buf_v['seg']).tolist())
    assert {SEG_ORGAN_0, SEG_ORGAN_1, SEG_VESSEL_1, SEG_MESH, SEG_BLOOD, SEG_BILE_ENTERIC, SEG_FASTENER}.issubset(segs_vb)


def test_3_native_multiview_render_throughput():
    """Verify batched native Nim 4-camera SRT rig renders at >100 FPS on CPU."""
    env = make_env('cholecystectomy', obs_mode = 'pixels', obs_image_size = (64, 64))
    env.reset(seed = 0)
    cams = [env._all_cameras(64, 64)[k] for k in SRT_CAMERA_NAMES]
    _ = env.sim.render_cameras(cams)  # warmup

    best_fps = 0.0
    for _ in range(3):
        t0 = time.perf_counter()
        for _ in range(20):
            imgs = env.sim.render_cameras(cams)
        best_fps = max(best_fps, 20 / (time.perf_counter() - t0))
    assert imgs.shape == (4, 64, 64, 3)
    assert best_fps > 100.0, f'expected >100 FPS for 4-cam 64x64 Nim rasterizer, got {best_fps:.1f} FPS'


class _TinyVideoEncoder(nn.Module):
    """Minimal patch-projection video encoder for fast 64x64 HLP tests (`AcceptVideoSwin` uses 224x224)."""
    def __init__(self, dim: int = 48, patch: int = 32):
        super().__init__()
        self.dim = dim
        self.proj = nn.Conv2d(3, dim, kernel_size = patch, stride = patch)

    def forward(self, video: torch.Tensor) -> torch.Tensor:
        b, _, t, _, _ = video.shape
        x = self.proj(rearrange(video, 'b c t h w -> (b t) c h w'))
        return rearrange(x, '(b t) d h w -> b (t h w) d', b = b, t = t)


def test_4_end_to_end_visuomotor_srt_h_training_and_rollout():
    """Verify full visuomotor SRT-H training (pixels + proprio + F/T, zero oracle) with EfficientNetImageModel & MOSS."""
    env = make_env(
        'cholecystectomy', randomize_scale = 0.002, max_steps = 420,
        obs_mode = 'pixels', obs_image_size = (64, 64),
    )
    demo = collect_chole_demo(env, seed = 0, randomize_scale = 0.002)
    assert demo.is_success and demo.images is not None
    assert demo.states.shape[1] == 25
    assert demo.images.shape[1:] == (4, 64, 64, 3)

    ds = build_demo_dataset([demo], action_chunk_len = 6, pad_left_jaw = -1.0, pad_right_jaw = 1.0)
    assert ds.images is not None and ds.images.dtype == torch.uint8

    te = build_orthogonal_command_embeds(len(CHOLE_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(CHOLE_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    srt = build_srt_policy(
        hierarchical = True,
        dim_joint = env.joint_dim,
        dim_tactile = env.tactile_dim,
        action_norm_stats = ds.action_norm_stats,
        task_commands = CHOLE_PHASES,
        corrective_commands = CHOLE_CORRECTIVE_COMMANDS,
        task_embeds = te,
        corrective_embeds = ce,
        dim = 48,
        encoder_depth = 1,
        decoder_depth = 1,
        heads = 4,
        dim_head = 16,
        action_chunk_len = 6,
        high_level_freq = 2,
        low_level_query_freq = 6,
        temporal_ensemble_k = None,
        use_vision = True,
        video_encoder = _TinyVideoEncoder(dim = 48),
        freeze_image_model = False,
        max_video_frames = 4,
        video_moss_kwargs = dict(),
    )
    assert isinstance(srt.low_level_policy.image_model, EfficientNetImageModel)

    # Verify gradients flow end-to-end through BOTH EfficientNetImageModel and high-level video encoder
    idx = torch.arange(4)
    loss, _ = srt(
        video = images_to_video_tensor(ds.images[idx]),
        joint_state = ds.states[idx],
        tactile_input = ds.tactiles[idx].unsqueeze(1),
        actions = ds.action_chunks[idx],
        task_labels = ds.phase_ids[idx],
        is_corrective_labels = torch.zeros(4, dtype = torch.long),
        temperature = 0.1,
        return_loss_breakdown = True,
    )
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in srt.low_level_policy.image_model.parameters())
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in srt.high_level_policy.accept_video_wrapper.parameters())

    # Freeze EfficientNet backbone for fast CPU training check and verify both losses decrease
    srt.low_level_policy.freeze_image_model = True
    hist = train_srt_policy(
        srt, ds, hierarchical = True,
        steps = 16, batch_size = 12, lr = 2e-3, seed = 0,
    )
    assert float(np.mean(hist['low_level'][-4:])) < float(np.mean(hist['low_level'][:4]))
    assert float(np.mean(hist['high_level'][-4:])) < float(np.mean(hist['high_level'][:4]))

    # Evaluate HLP accuracy directly from pixel video on a strided slice of the demo
    sub_demo = type(demo)(
        states = demo.states[::16], tactiles = demo.tactiles[::16], actions = demo.actions[::16],
        phase_ids = demo.phase_ids[::16], phases = demo.phases[::16], right_tools = demo.right_tools[::16],
        is_success = demo.is_success, metrics = demo.metrics, frames = [], images = demo.images[::16],
    )
    acc, gt, pred = evaluate_hlp_accuracy(srt, [sub_demo], ds)
    assert 0.0 <= acc <= 1.0 and len(gt) == len(pred)

    rollout = run_chole_rollout(srt, env, ds, seed = 100, tool_policy = 'hlp', max_steps = 12)
    assert rollout['steps'] == 12 and len(rollout['pred_phases']) == 12
    assert all(0 <= p < len(CHOLE_PHASES) for p in rollout['pred_phases'])

    # Reuse the cached EfficientNetImageModel to smoke-check pixel mode on Appendectomy & Suturing too
    eff = srt.low_level_policy.image_model
    env_a = make_env('appendectomy', obs_mode = 'pixels', obs_image_size = (64, 64), max_steps = 440)
    demo_a = collect_append_demo(env_a, seed = 0, randomize_scale = 0.0)
    assert demo_a.is_success and demo_a.images is not None
    ds_a = build_demo_dataset([demo_a], action_chunk_len = 4, pad_left_jaw = 1.0, pad_right_jaw = -1.0)
    srt_a = build_srt_policy(
        hierarchical = True, dim_joint = env_a.joint_dim, dim_tactile = env_a.tactile_dim,
        action_norm_stats = ds_a.action_norm_stats,
        task_commands = APPEND_PHASES, corrective_commands = APPEND_CORRECTIVE_COMMANDS,
        task_embeds = build_orthogonal_command_embeds(len(APPEND_PHASES), dim = 32, seed = 42),
        corrective_embeds = build_orthogonal_command_embeds(len(APPEND_CORRECTIVE_COMMANDS), dim = 32, seed = 99),
        dim = 48, encoder_depth = 1, decoder_depth = 1, heads = 4, dim_head = 16,
        action_chunk_len = 4, high_level_freq = 2, low_level_query_freq = 4, temporal_ensemble_k = None,
        use_vision = True, image_model = eff, video_encoder = _TinyVideoEncoder(dim = 48), max_video_frames = 4,
    )
    res_a = run_append_rollout(srt_a, env_a, ds_a, seed = 0, tool_policy = 'hlp', max_steps = 8)
    assert res_a['steps'] == 8

    env_s = make_env('suturing', task = 'knot_tying', obs_mode = 'pixels', obs_image_size = (64, 64), max_steps = 320)
    demo_s = collect_knot_tie_demo(env_s, seed = 0, randomize_scale = 0.0)
    assert demo_s.is_success and demo_s.images is not None
    ds_s = build_demo_dataset([demo_s], action_chunk_len = 4)
    srt_s = build_srt_policy(
        hierarchical = True, dim_joint = env_s.joint_dim, dim_tactile = env_s.tactile_dim,
        action_norm_stats = ds_s.action_norm_stats,
        task_commands = KNOT_TIE_PHASES, corrective_commands = SUTURE_CORR,
        task_embeds = build_orthogonal_command_embeds(len(KNOT_TIE_PHASES), dim = 32, seed = 42),
        corrective_embeds = build_orthogonal_command_embeds(len(SUTURE_CORR), dim = 32, seed = 99),
        dim = 48, encoder_depth = 1, decoder_depth = 1, heads = 4, dim_head = 16,
        action_chunk_len = 4, high_level_freq = 2, low_level_query_freq = 4, temporal_ensemble_k = None,
        use_vision = True, image_model = eff, video_encoder = _TinyVideoEncoder(dim = 48), max_video_frames = 4,
    )
    res_s = run_closed_loop_rollout(srt_s, env_s, ds_s, seed = 0, max_steps = 8)
    assert res_s['steps'] == 8

    env_h = make_env('inguinal_hernia', obs_mode = 'pixels', obs_image_size = (64, 64), max_steps = 460)
    demo_h = collect_hernia_demo(env_h, seed = 0, randomize_scale = 0.0)
    assert demo_h.is_success and demo_h.images is not None
    assert demo_h.states.shape[1] == 24
    ds_h = build_demo_dataset([demo_h], action_chunk_len = 4, pad_left_jaw = -1.0, pad_right_jaw = 1.0)
    srt_h = build_srt_policy(
        hierarchical = True, dim_joint = env_h.joint_dim, dim_tactile = env_h.tactile_dim,
        action_norm_stats = ds_h.action_norm_stats,
        task_commands = HERNIA_PHASES, corrective_commands = HERNIA_CORRECTIVE_COMMANDS,
        task_embeds = build_orthogonal_command_embeds(len(HERNIA_PHASES), dim = 32, seed = 42),
        corrective_embeds = build_orthogonal_command_embeds(len(HERNIA_CORRECTIVE_COMMANDS), dim = 32, seed = 99),
        dim = 48, encoder_depth = 1, decoder_depth = 1, heads = 4, dim_head = 16,
        action_chunk_len = 4, high_level_freq = 2, low_level_query_freq = 4, temporal_ensemble_k = None,
        use_vision = True, image_model = eff, video_encoder = _TinyVideoEncoder(dim = 48), max_video_frames = 4,
    )
    res_h = run_hernia_rollout(srt_h, env_h, ds_h, seed = 0, tool_policy = 'hlp', max_steps = 8)
    assert res_h['steps'] == 8


def test_5_appendectomy_state_to_vision_dagger_distillation_smoke(tmp_path):
    """Verify the shared state-to-vision DAgger distillation pipeline end-to-end on Appendectomy."""
    dev = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    te = build_orthogonal_command_embeds(len(APPEND_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(APPEND_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    out = run_state_to_vision_distillation(
        make_env_fn = lambda **kw: make_env('appendectomy', randomize_scale = 0.002, **kw),
        collect_demo_fn = lambda env, s: collect_append_demo(env, seed = s, randomize_scale = 0.002, speed_frac = 1.0),
        expert_fn = lambda env: append_expert_action(env, speed_frac = 1.0),
        rollout_fn = lambda m, e, ds, **kw: run_append_rollout(m, e, ds, tool_policy = 'hlp', **kw),
        task_commands = APPEND_PHASES,
        corrective_commands = APPEND_CORRECTIVE_COMMANDS,
        task_embeds = te,
        corrective_embeds = ce,
        phase_to_right_tool = APPEND_PHASE_TO_RIGHT_TOOL,
        out = str(tmp_path),
        prefix = 'append',
        eval_seeds = [100],
        n_train_demos = 1,
        distill_seeds = [0],
        image_size = 224,
        dim = 48,
        depth = 1,
        train_max_steps = 280,
        eval_max_steps = 280,
        pixel_eval_max_steps = 4,
        teacher_eval_weight = 0.6,
        teacher_kwargs = dict(pretrain_steps = 16, pretrain_epochs = 2, cycles = 1, collect_steps = 8, epochs = 2, batch_size = 8),
        distill_kwargs = dict(pretrain_steps = 8, pretrain_epochs = 2, cycles = 1, collect_steps = 4, epochs = 2, batch_size = 4, buffer_size = 32),
        train_device = dev,
        eval_device = dev,
    )

    student = out['student']
    assert out['dataset'].obs_mean.shape == (25,) and out['dataset'].tac_mean.shape == (18,)
    assert len(out['srt_hist']['total']) > 0 and all(np.isfinite(out['srt_hist']['total']))
    assert len(out['srt_hist']['aux']) > 0 and all(np.isfinite(out['srt_hist']['aux']))
    assert 0.0 <= out['hlp_acc'] <= 1.0
    assert out['best']['steps'] == 4 and all(0 <= p < len(APPEND_PHASES) for p in out['best']['pred_phases'])
    assert (tmp_path / 'append_teacher_ckpt.pt').exists() and (tmp_path / 'append_srt_ckpt.pt').exists()
    # verify all temporary training hooks were cleaned up
    assert len(student.high_level_policy.transformer._forward_hooks) == 0
    assert len(student.low_level_policy.encoder._forward_hooks) == 0
    assert len(student.low_level_policy.decoder._forward_hooks) == 0


def test_6_inguinal_hernia_state_to_vision_dagger_distillation_smoke(tmp_path):
    """Verify the shared state-to-vision DAgger distillation pipeline end-to-end on InguinalHerniaEnv."""
    dev = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    te = build_orthogonal_command_embeds(len(HERNIA_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(HERNIA_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    out = run_state_to_vision_distillation(
        make_env_fn = lambda **kw: make_env('inguinal_hernia', randomize_scale = 0.002, **kw),
        collect_demo_fn = lambda env, s: collect_hernia_demo(env, seed = s, randomize_scale = 0.002, speed_frac = 0.85),
        expert_fn = lambda env: hernia_expert_action(env, speed_frac = 0.85),
        rollout_fn = lambda m, e, ds, **kw: run_hernia_rollout(m, e, ds, tool_policy = 'hlp', **kw),
        task_commands = HERNIA_PHASES,
        corrective_commands = HERNIA_CORRECTIVE_COMMANDS,
        task_embeds = te,
        corrective_embeds = ce,
        phase_to_right_tool = HERNIA_PHASE_TO_RIGHT_TOOL,
        out = str(tmp_path),
        prefix = 'hernia',
        eval_seeds = [100],
        n_train_demos = 1,
        distill_seeds = [0],
        image_size = 224,
        dim = 48,
        depth = 1,
        train_max_steps = 300,
        eval_max_steps = 300,
        pixel_eval_max_steps = 4,
        teacher_eval_weight = 0.6,
        teacher_kwargs = dict(pretrain_steps = 16, pretrain_epochs = 2, cycles = 1, collect_steps = 8, epochs = 2, batch_size = 8),
        distill_kwargs = dict(pretrain_steps = 8, pretrain_epochs = 2, cycles = 1, collect_steps = 4, epochs = 2, batch_size = 4, buffer_size = 32),
        train_device = dev,
        eval_device = dev,
    )

    student = out['student']
    assert out['dataset'].obs_mean.shape == (24,) and out['dataset'].tac_mean.shape == (18,)
    assert len(out['srt_hist']['total']) > 0 and all(np.isfinite(out['srt_hist']['total']))
    assert len(out['srt_hist']['aux']) > 0 and all(np.isfinite(out['srt_hist']['aux']))
    assert 0.0 <= out['hlp_acc'] <= 1.0
    assert out['best']['steps'] == 4 and all(0 <= p < len(HERNIA_PHASES) for p in out['best']['pred_phases'])
    assert (tmp_path / 'hernia_teacher_ckpt.pt').exists() and (tmp_path / 'hernia_srt_ckpt.pt').exists()
    assert len(student.high_level_policy.transformer._forward_hooks) == 0
    assert len(student.low_level_policy.encoder._forward_hooks) == 0
    assert len(student.low_level_policy.decoder._forward_hooks) == 0


def test_7_ventral_hernia_state_to_vision_dagger_distillation_smoke(tmp_path):
    """Verify the shared state-to-vision DAgger distillation pipeline end-to-end on VentralHerniaEnv (IPOM-Plus)."""
    dev = torch.device('mps') if torch.backends.mps.is_available() else torch.device('cpu')
    te = build_orthogonal_command_embeds(len(VENTRAL_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(VENTRAL_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    out = run_state_to_vision_distillation(
        make_env_fn = lambda **kw: make_env('ventral_hernia', randomize_scale = 0.002, **kw),
        collect_demo_fn = lambda env, s: collect_ventral_demo(env, seed = s, randomize_scale = 0.002, speed_frac = 0.85),
        expert_fn = lambda env: ventral_expert_action(env, speed_frac = 0.85),
        rollout_fn = lambda m, e, ds, **kw: run_ventral_rollout(m, e, ds, tool_policy = 'hlp', **kw),
        task_commands = VENTRAL_PHASES,
        corrective_commands = VENTRAL_CORRECTIVE_COMMANDS,
        task_embeds = te,
        corrective_embeds = ce,
        phase_to_right_tool = VENTRAL_PHASE_TO_RIGHT_TOOL,
        out = str(tmp_path),
        prefix = 'ventral',
        eval_seeds = [100],
        n_train_demos = 1,
        distill_seeds = [0],
        image_size = 224,
        dim = 48,
        depth = 1,
        train_max_steps = 320,
        eval_max_steps = 320,
        pixel_eval_max_steps = 4,
        teacher_eval_weight = 0.6,
        teacher_kwargs = dict(pretrain_steps = 16, pretrain_epochs = 2, cycles = 1, collect_steps = 8, epochs = 2, batch_size = 8),
        distill_kwargs = dict(pretrain_steps = 8, pretrain_epochs = 2, cycles = 1, collect_steps = 4, epochs = 2, batch_size = 4, buffer_size = 32),
        train_device = dev,
        eval_device = dev,
    )

    student = out['student']
    assert out['dataset'].obs_mean.shape == (25,) and out['dataset'].tac_mean.shape == (18,)
    assert len(out['srt_hist']['total']) > 0 and all(np.isfinite(out['srt_hist']['total']))
    assert len(out['srt_hist']['aux']) > 0 and all(np.isfinite(out['srt_hist']['aux']))
    assert 0.0 <= out['hlp_acc'] <= 1.0
    assert out['best']['steps'] == 4 and all(0 <= p < len(VENTRAL_PHASES) for p in out['best']['pred_phases'])
    assert (tmp_path / 'ventral_teacher_ckpt.pt').exists() and (tmp_path / 'ventral_srt_ckpt.pt').exists()
    assert len(student.high_level_policy.transformer._forward_hooks) == 0
    assert len(student.low_level_policy.encoder._forward_hooks) == 0
    assert len(student.low_level_policy.decoder._forward_hooks) == 0
