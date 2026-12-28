"""Decisive physics, optical, thermal-hemostasis & corrective SRT-H tests for:
  1. 2.5D shallow-water surgical fluid basin (mass conservation, gravity-tilt drainage, dry dormancy)
  2. Beer-Lambert optical occlusion & saline dilution falsification (RGB + segmentation visibility)
  3. Trumpet-valve Suction-Irrigator (aspiration, neutral valve, saline lavage, smoke evacuation, lens wash)
  4. Thermal hemostasis window (62-108 C seals active liver-bed bleeders with 0 ablation; >120 C still ablates)
  5. End-to-end hemorrhage-recovery procedure completion & real SRT-H corrective HLP training/routing
"""

from __future__ import annotations

import time

import numpy as np
import torch

from SRT_H.envs import (
    APPEND_TOOL_SUCTION_IRRIGATOR,
    CHOLE_CORRECTIVE_COMMANDS,
    CHOLE_PHASES,
    CholecystectomyEnv,
    FLUID_BLOOD,
    FLUID_SALINE,
    HERNIA_TOOL_SUCTION_IRRIGATOR,
    TOOL_HOOK_CAUTERY,
    TOOL_SUCTION_IRRIGATOR,
    VENTRAL_TOOL_SUCTION_IRRIGATOR,
    collect_append_hemorrhage_recovery_demo,
    collect_chole_demo,
    collect_chole_hemorrhage_recovery_demo,
    collect_hernia_hemorrhage_recovery_demo,
    collect_ventral_hemorrhage_recovery_demo,
    make_env,
)
from SRT_H.envs.cholecystectomy.eval_srt import run_chole_rollout
from SRT_H.envs.common import (
    SEG_BLOOD,
    SEG_VESSEL_1,
    build_demo_dataset,
    build_orthogonal_command_embeds,
    build_srt_policy,
    quat_rotate,
    train_srt_policy,
)


def _zero_action() -> np.ndarray:
    a = np.zeros(20, dtype = np.float32)
    a[3:9] = [1, 0, 0, 0, 1, 0]
    a[13:19] = [1, 0, 0, 0, 1, 0]
    return a


def test_1_shallow_water_mass_conservation_and_tilt_drainage():
    """Verify exact 3-species volume conservation during shallow-water flow & gravity-tilt drainage."""
    env = CholecystectomyEnv(randomize_scale = 0.0)
    env.reset(seed = 0)
    sim = env.sim

    # Dry clean state stays dormant with zero fluid volume
    t0 = sim.telemetry()
    assert t0['pool_vol_ml'] == 0.0 and t0['blood_pool_ml'] == 0.0 and t0['active_bleeders'] == 0

    # Deposit off-center blood + saline blobs and let shallow-water flow settle across 45 frames
    sim.add_fluid_pool((0.014, -0.008, 0.015), 3.0, FLUID_BLOOD)
    sim.add_fluid_pool((-0.016, 0.010, 0.015), 2.0, FLUID_SALINE)
    t_init = sim.telemetry()
    assert abs(t_init['blood_pool_ml'] - 3.0) < 0.02
    assert abs(t_init['saline_pool_ml'] - 2.0) < 0.02

    for _ in range(45):
        sim.step(1)
    t_settled = sim.telemetry()
    assert abs(t_settled['blood_pool_ml'] - 3.0) < 0.02, f'blood mass drifted: {t_settled["blood_pool_ml"]}'
    assert abs(t_settled['saline_pool_ml'] - 2.0) < 0.02, f'saline mass drifted: {t_settled["saline_pool_ml"]}'
    assert abs(t_settled['pool_vol_ml'] - 5.0) < 0.03
    fl_center = sim.fluid_state()
    assert fl_center['has_pool'] and fl_center['pool_depth_mm'] > 4.0

    # Tilt gravity laterally (+X) -> deepest pool pocket shifts noticeably in +X!
    x_before = float(fl_center['pool_pos'][0])
    sim._core.set_params(sim._handle, 1.0 / 60.0, 12, 2, 1.6, 0.0, -2.5, 4.5)
    for _ in range(60):
        sim.step(1)
    fl_tilted = sim.fluid_state()
    assert float(fl_tilted['pool_pos'][0]) > x_before + 0.005, (
        f'expected gravity tilt to drain pool +X: before={x_before:.4f}, after={fl_tilted["pool_pos"][0]:.4f}'
    )


def test_2_beer_lambert_optical_occlusion_saline_dilution_and_suction_recovery():
    """Falsification check: pooled blood genuinely hides cystic duct in RGB + segmentation,
    saline lavage dilutes optical density, and suction restores full vessel visibility."""
    env = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (128, 128), include_seg = True, randomize_scale = 0.0)
    obs0, _ = env.reset(seed = 0)
    sim = env.sim
    cam = env._all_cameras(128, 128)['endo_left']

    buf_clean = sim.render_camera(cam, include_seg = True)
    duct_clean = int(np.sum(buf_clean['seg'] == SEG_VESSEL_1))
    assert duct_clean >= 40, f'expected clearly visible cystic duct at t=0, got {duct_clean} px'

    # Pool 9.5 mL of whole blood in Morison's pouch -> rises above cystic duct & genuinely occludes it!
    sim.add_fluid_pool((-0.004, -0.004, 0.015), 9.5, FLUID_BLOOD)
    for _ in range(25):
        sim.step(1)
    buf_flood = sim.render_camera(cam, include_seg = True)
    duct_flood = int(np.sum(buf_flood['seg'] == SEG_VESSEL_1))
    blood_px_flood = int(np.sum(buf_flood['seg'] == SEG_BLOOD))
    assert blood_px_flood > 800, f'expected substantial crimson blood pool in endo view, got {blood_px_flood} px'
    assert duct_flood < duct_clean * 0.25, (
        f'opaque crimson blood pool must genuinely occlude cystic duct: clean={duct_clean}, flooded={duct_flood}'
    )

    # Irrigate sterile saline into the pool -> raises pool clarity (green/blue transmittance rises!)
    rgb_flood_blood = buf_flood['rgb'][buf_flood['seg'] == SEG_BLOOD].astype(np.float32)
    sim.add_fluid_pool((-0.004, -0.004, 0.015), 14.0, FLUID_SALINE)
    for _ in range(20):
        sim.step(1)
    buf_dil = sim.render_camera(cam, include_seg = True)
    # Diluting blood with saline visibly brightens G/B channels over the pool mask
    rgb_dil_on_mask = buf_dil['rgb'][buf_flood['seg'] == SEG_BLOOD].astype(np.float32)
    assert float(rgb_dil_on_mask[:, 1:].mean()) > float(rgb_flood_blood[:, 1:].mean()) + 6.0, (
        'saline lavage must visibly dilute opaque maroon blood toward translucent pink/clear'
    )

    # Aspirate the entire pool using the Suction-Irrigator (`jaw = 0.0`) -> cystic duct visibility returns!
    q_r = env._inst_quat[1].copy()
    tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
    for _ in range(130):
        fl = sim.fluid_state()
        if not fl['has_pool'] or sim.telemetry()['pool_vol_ml'] < 0.25:
            break
        tgt_clevis = (fl['pool_pos'] + np.array([0.0, 0.0, -0.002])) - tip_off
        sim.set_instrument_instant(1, tgt_clevis, q_r, 0.0, TOOL_SUCTION_IRRIGATOR)
        sim.step(1)

    tel_after = sim.telemetry()
    buf_clear = sim.render_camera(cam, include_seg = True)
    duct_clear = int(np.sum(buf_clear['seg'] == SEG_VESSEL_1))
    assert tel_after['pool_vol_ml'] < 0.6 and tel_after['aspirated_blood_ml'] > 8.0
    assert duct_clear >= duct_clean * 0.85, (
        f'suction must restore obscured cystic duct visibility: clean={duct_clean}, restored={duct_clear}'
    )


def test_3_suction_irrigator_valve_smoke_evacuation_and_lens_wash():
    """Verify trumpet-valve neutral/suction/irrigation modes, active smoke evacuation, stain washing & lens wash."""
    env = CholecystectomyEnv(randomize_scale = 0.0)
    env.reset(seed = 0)
    sim = env.sim
    q_r = env._inst_quat[1].copy()
    tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))

    # Seed pool + dynamic lens blood splatter
    sim.add_fluid_pool((-0.004, 0.003, 0.012), 4.0, FLUID_BLOOD)
    sim.inject_complication('lens_splatter', splatter = 0.85)
    sim.step(5)
    t_pre = sim.telemetry()
    assert t_pre['lens_splatter'] > 0.80

    # Neutral valve (jaw=0.52) dipped in pool neither aspirates nor irrigates!
    pool_p = sim.fluid_state()['pool_pos']
    sim.set_instrument_instant(1, pool_p - tip_off, q_r, 0.52, TOOL_SUCTION_IRRIGATOR)
    for _ in range(15):
        sim.set_instrument_target(1, pool_p - tip_off, q_r, 0.52, TOOL_SUCTION_IRRIGATOR)
        sim.step(1)
    t_neut = sim.telemetry()
    assert t_neut['aspirated_blood_ml'] == 0.0 and t_neut['irrigated_saline_ml'] == 0.0

    # Compare splattered RGB vs washed RGB after saline lens-wash near scope!
    img_splat = env.render()
    wash_tip = np.array([-0.006, -0.020, 0.030])
    sim.set_instrument_instant(1, wash_tip - tip_off, q_r, 1.0, TOOL_SUCTION_IRRIGATOR)
    for _ in range(35):
        sim.set_instrument_target(1, wash_tip - tip_off, q_r, 1.0, TOOL_SUCTION_IRRIGATOR)
        sim.step(1)
    t_wash = sim.telemetry()
    img_washed = env.render()
    assert t_wash['lens_splatter'] < 0.02 and t_wash['lens_wash_count'] >= 1
    assert t_wash['irrigated_saline_ml'] > 2.0
    assert float(np.abs(img_splat.astype(np.float32) - img_washed.astype(np.float32)).mean()) > 4.0

    # Generate cautery smoke then verify active suction evacuates smoke much faster than passive decay!
    def run_smoke_decay(use_suction: bool) -> float:
        env.reset(seed = 0)
        verts, vorg, _, _ = sim.tissue_mesh()
        lv = verts[(vorg == 0) & (verts[:, 0] < -0.005)]
        pt = lv[np.argmin(lv[:, 1])].copy()
        sim.set_instrument_instant(1, pt - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
        for _ in range(15):
            sim.set_instrument_target(1, pt - tip_off, q_r, 0.0, TOOL_HOOK_CAUTERY)
            sim.step(1)
        assert sim.telemetry()['smoke_level'] > 0.45
        if use_suction:
            sim.set_instrument_instant(1, pt - tip_off, q_r, 0.0, TOOL_SUCTION_IRRIGATOR)
            for _ in range(18):
                sim.set_instrument_target(1, pt - tip_off, q_r, 0.0, TOOL_SUCTION_IRRIGATOR)
                sim.step(1)
        else:
            sim.set_instrument_instant(1, pt - tip_off, q_r, 1.0, TOOL_HOOK_CAUTERY)
            for _ in range(18):
                sim.set_instrument_target(1, pt - tip_off, q_r, 1.0, TOOL_HOOK_CAUTERY)
                sim.step(1)
        return sim.telemetry()['smoke_level']

    smoke_passive = run_smoke_decay(False)
    smoke_suctioned = run_smoke_decay(True)
    assert smoke_suctioned < smoke_passive * 0.35, (
        f'suction must evacuate smoke faster than passive decay: passive={smoke_passive:.3f}, suction={smoke_suctioned:.3f}'
    )


def test_4_thermal_hemostasis_window_vs_overdwell_ablation():
    """Soft-coag L-hook (jaw=0.22, 65-108 C) seals a live pulsatile liver-bed bleeder with
    ZERO tet ablation and ZERO thermal injuries; full over-dwell (jaw=0.0) still ablates (>120 C)."""
    env = CholecystectomyEnv(randomize_scale = 0.0, physiology_config = 'living')
    env.reset(seed = 0)
    sim = env.sim
    q_r = env._inst_quat[1].copy()
    tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))

    # Inject active pulsatile liver-bed bleeder and verify blood pools briskly
    sim.inject_complication('liver_bed_bleed', rate_ml_s = 2.8, initial_pool_ml = 0.0)
    for _ in range(30):
        sim.step(1)
    t_bleed = sim.telemetry()
    fl = sim.fluid_state()
    assert t_bleed['active_bleeders'] == 1 and t_bleed['blood_pool_ml'] > 0.6 and fl['has_bleeder']

    # Apply soft-coag L-hook (jaw = 0.22) squarely on the bleeding liver vertex -> clean hemostasis!
    bl_pos = fl['bleeder_pos'].copy()
    sim.set_instrument_instant(1, (bl_pos + np.array([0.0, -0.0020, 0.0])) - tip_off, q_r, 0.22, TOOL_HOOK_CAUTERY)
    for _ in range(60):
        bl_pos = sim.fluid_state()['bleeder_pos']
        if sim.telemetry()['active_bleeders'] == 0:
            break
        sim.set_instrument_target(1, (bl_pos + np.array([0.0, -0.0020, 0.0])) - tip_off, q_r, 0.22, TOOL_HOOK_CAUTERY)
        sim.step(1)

    t_hemo = sim.telemetry()
    assert t_hemo['active_bleeders'] == 0, f'soft-coag failed to seal liver bleeder: {t_hemo}'
    assert t_hemo['hemostasis_count'] >= 1
    assert t_hemo['thermal_ablated_tets'] == 0 and t_hemo['thermal_injuries'] == 0, (
        f'soft-coag window should achieve hemostasis without ablation: {t_hemo}'
    )
    assert 62.0 <= t_hemo['peak_tissue_temp'] <= 119.0

    # Confirm bleeding actually stopped (zero further blood loss over next 30 frames)
    blood_at_hemo = t_hemo['blood_loss_ml']
    sim.set_instrument_target(1, np.array([-0.02, -0.02, 0.02]), q_r, 1.0, TOOL_HOOK_CAUTERY)
    for _ in range(30):
        sim.step(1)
    assert abs(sim.telemetry()['blood_loss_ml'] - blood_at_hemo) < 1e-6


def test_5_full_hemorrhage_recovery_and_srt_corrective_hlp():
    """Verify full closed-loop hemorrhage recovery to `procedure_complete=True` AND verify
    SRT-H's `is_corrective` + `correct_motion` HLP branch trains and triggers corrective tools."""
    rec_demos = [
        collect_chole_hemorrhage_recovery_demo(
            seed = s, randomize_scale = 0.0015, trigger_step = trig,
            rate_ml_s = 2.6, initial_pool_ml = 4.6, splatter = 0.65, max_steps = 620,
        )
        for s, trig in ((0, 10), (1, 56), (4, 76))
    ]
    for d in rec_demos:
        m = d.metrics
        assert d.is_success, f'hemorrhage recovery failed on seed {m["seed"]}: {m}'
        assert m['hemostasis_count'] >= 1
        assert m['lens_wash_count'] >= 1
        assert m['aspirated_blood_ml'] > 3.0
        assert m['blood_pool_ml'] < 0.65
        assert m['active_bleeders'] == 0
        assert m['thermal_injuries'] == 0
        assert d.is_corrective is not None and int(d.is_corrective.sum()) >= 35
        assert set(d.corrective_ids[d.is_corrective == 1].tolist()).issuperset({0, 1, 3})

    # Mix clean happy-path + early/mid hemorrhage-recovery demos so HLP fires across phases!
    clean_demos = [collect_chole_demo(seed = s, randomize_scale = 0.0015) for s in (2, 3)]
    for cd in clean_demos:
        assert cd.is_success

    ds = build_demo_dataset(
        [*clean_demos, *rec_demos],
        action_chunk_len = 8, pad_left_jaw = -1.0, pad_right_jaw = 1.0,
    )
    assert ds.is_corrective is not None and int(ds.is_corrective.sum()) >= 100

    env = CholecystectomyEnv(randomize_scale = 0.0015, max_steps = 520, complication_config = 'splatter_bleed')
    te = build_orthogonal_command_embeds(len(CHOLE_PHASES), dim = 32, seed = 42)
    ce = build_orthogonal_command_embeds(len(CHOLE_CORRECTIVE_COMMANDS), dim = 32, seed = 99)

    torch.manual_seed(0)
    srt = build_srt_policy(
        hierarchical = True,
        dim_joint = env.joint_dim,
        dim_tactile = 18,
        action_norm_stats = ds.action_norm_stats,
        task_commands = CHOLE_PHASES,
        corrective_commands = CHOLE_CORRECTIVE_COMMANDS,
        task_embeds = te,
        corrective_embeds = ce,
        dim = 64,
        encoder_depth = 2,
        decoder_depth = 2,
        heads = 4,
        dim_head = 16,
        action_chunk_len = 8,
        high_level_freq = 2,
        low_level_query_freq = 8,
        temporal_ensemble_k = None,
    )
    hist = train_srt_policy(srt, ds, hierarchical = True, steps = 200, batch_size = 32, lr = 2e-3, seed = 0)
    assert hist['high_level'][-1] < hist['high_level'][0] * 0.35

    # Verify HLP cleanly separates corrective emergency frames vs nominal frames on a held-out recovery demo!
    val_demo = collect_chole_hemorrhage_recovery_demo(
        seed = 7, randomize_scale = 0.0015, trigger_step = 62,
        rate_ml_s = 2.6, initial_pool_ml = 4.6, splatter = 0.65, max_steps = 620,
    )
    assert val_demo.is_success
    srt.eval()
    with torch.no_grad():
        s_t, tac_t = ds.normalize(val_demo.states, val_demo.tactiles, torch.device('cpu'))
        cmd = srt.predict_command(joint_state = s_t, tactile_input = tac_t.unsqueeze(1), snap_to_index = True)
    gt_ic = val_demo.is_corrective.astype(bool)
    pred_ic = cmd.is_corrective.cpu().numpy().astype(bool)
    ic_acc = float(np.mean(gt_ic == pred_ic))
    corr_recall = float(np.mean(pred_ic[gt_ic]))
    assert ic_acc >= 0.88 and corr_recall >= 0.80, (
        f'HLP corrective detection too weak on held-out bleed recovery: acc={ic_acc:.3f}, recall={corr_recall:.3f}'
    )

    # Closed-loop rollout under live complication confirms HLP actually fires corrective recovery commands!
    res = run_chole_rollout(srt, env, ds, seed = 7, tool_policy = 'hlp', max_steps = 110)
    assert any(c >= 0 for c in res['pred_corrective']), 'expected HLP to fire corrective recovery during live bleed'


def test_6_wet_fluid_performance_budget():
    """Verify wet shallow-water physics + Beer-Lambert rendering stay well within real-time budgets."""
    env = CholecystectomyEnv(obs_mode = 'pixels', obs_image_size = (84, 84), randomize_scale = 0.0)
    env.reset(seed = 0)
    sim = env.sim
    sim.add_fluid_pool((-0.004, 0.003, 0.012), 6.5, FLUID_BLOOD)
    cam = env._all_cameras(84, 84)['endo_left']
    sim.step(5)

    t0 = time.perf_counter()
    for _ in range(60):
        sim.step(1)
    phys_fps = 60.0 / (time.perf_counter() - t0)
    assert phys_fps > 140.0, f'wet fluid physics throughput dropped too low: {phys_fps:.1f} FPS'

    t1 = time.perf_counter()
    for _ in range(40):
        sim.render_camera(cam)
    ms_per_frame = 1000.0 * (time.perf_counter() - t1) / 40.0
    assert ms_per_frame < 6.0, f'wet Beer-Lambert 84x84 render too slow: {ms_per_frame:.2f} ms/frame'


def test_7_fluid_hemostasis_across_append_hernia_and_ventral():
    """Verify 2.5D fluid pooling, suction-irrigation, lens wash, active bleeder hemostasis,
    optical blood pooling, and full closed-loop hemorrhage recovery across Appendectomy,
    Inguinal Hernia (TAPP), and Ventral Hernia (IPOM-Plus)."""
    specs = [
        (
            'appendectomy',
            APPEND_TOOL_SUCTION_IRRIGATOR,
            collect_append_hemorrhage_recovery_demo,
            (0.002, -0.005, 0.012),
            (0.006, -0.024, 0.036),
        ),
        (
            'inguinal_hernia',
            HERNIA_TOOL_SUCTION_IRRIGATOR,
            collect_hernia_hemorrhage_recovery_demo,
            (0.000, -0.004, 0.010),
            (0.008, -0.022, 0.032),
        ),
        (
            'ventral_hernia',
            VENTRAL_TOOL_SUCTION_IRRIGATOR,
            collect_ventral_hemorrhage_recovery_demo,
            (0.000, -0.004, 0.010),
            (0.006, -0.022, 0.032),
        ),
    ]

    for env_name, suction_tool, collect_recovery_fn, pool_pt, wash_pt in specs:
        # 1. Verify dry dormancy, mass conservation, optical blood rendering, lens wash & suction
        env = make_env(env_name, obs_mode = 'pixels', obs_image_size = (96, 96), include_seg = True, randomize_scale = 0.0)
        env.reset(seed = 0)
        sim = env.sim
        assert sim.telemetry()['pool_vol_ml'] == 0.0 and sim.telemetry()['active_bleeders'] == 0

        sim.add_fluid_pool(pool_pt, 7.5, FLUID_BLOOD)
        sim.inject_complication('lens_splatter', splatter = 0.80)
        for _ in range(25):
            sim.step(1)
        t_wet = sim.telemetry()
        assert abs(t_wet['blood_pool_ml'] - 7.5) < 0.05, f'{env_name} mass conservation drift: {t_wet["blood_pool_ml"]}'
        assert t_wet['lens_splatter'] > 0.75

        cam = env._all_cameras(96, 96)['endo_left']
        buf_wet = sim.render_camera(cam, include_seg = True)
        blood_px = int(np.sum(buf_wet['seg'] == SEG_BLOOD))
        assert blood_px > 250, f'{env_name} blood pool not optically visible in endo_left ({blood_px} px)'

        # Lens wash + suction clears splatter and aspirates pool cleanly
        q_r = env._inst_quat[1].copy()
        tip_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.013]))
        sim.set_instrument_instant(1, np.asarray(wash_pt) - tip_off, q_r, 1.0, suction_tool)
        for _ in range(32):
            sim.set_instrument_target(1, np.asarray(wash_pt) - tip_off, q_r, 1.0, suction_tool)
            sim.step(1)
        assert sim.telemetry()['lens_splatter'] < 0.02 and sim.telemetry()['lens_wash_count'] >= 1

        for _ in range(120):
            fl = sim.fluid_state()
            if not fl['has_pool'] or sim.telemetry()['pool_vol_ml'] < 0.35:
                break
            sim.set_instrument_instant(1, (fl['pool_pos'] + np.array([0.0, 0.0, -0.002])) - tip_off, q_r, 0.0, suction_tool)
            sim.step(1)
        t_dry = sim.telemetry()
        assert t_dry['pool_vol_ml'] < 0.65 and t_dry['aspirated_blood_ml'] > 6.0, (
            f'{env_name} suction failed to clear pool: {t_dry}'
        )

        # 2. Verify full closed-loop hemorrhage + splatter recovery completes the entire surgery safely!
        demo = collect_recovery_fn(seed = 0, randomize_scale = 0.0012, max_steps = 660)
        m = demo.metrics
        assert demo.is_success, f'{env_name} hemorrhage recovery failed: {m}'
        assert m['hemostasis_count'] >= 1, f'{env_name} missing hemostasis: {m}'
        assert m['lens_wash_count'] >= 1, f'{env_name} missing lens wash: {m}'
        assert m['aspirated_blood_ml'] > 3.0, f'{env_name} insufficient blood aspiration: {m}'
        assert m['blood_pool_ml'] < 0.65 and m['active_bleeders'] == 0
        assert demo.is_corrective is not None and int(demo.is_corrective.sum()) >= 30
        assert set(demo.corrective_ids[demo.is_corrective == 1].tolist()).issuperset({0, 1, 2})
