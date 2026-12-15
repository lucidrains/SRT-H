"""Verification tests for major clinical anatomical variations in Cholecystectomy and Appendectomy."""

from __future__ import annotations

import numpy as np
import pytest

from SRT_H.envs import (
    APPEND_PHASE_TO_RIGHT_TOOL,
    AppendectomyEnv,
    CholecystectomyEnv,
    PHASE_TO_RIGHT_TOOL,
    VALID_APPEND_VARIANTS,
    VALID_CHOLE_VARIANTS,
    append_expert_action,
    chole_expert_action,
    collect_append_demo,
    collect_chole_demo,
)


def test_chole_variant_geometry_and_visual_distinctiveness():
    """Verify low_parallel_duct and caterpillar_artery are geometrically & visually distinct from classic."""
    imgs = {}
    stats = {}
    for var in ('classic', 'low_parallel_duct', 'caterpillar_artery'):
        env = CholecystectomyEnv(
            anatomy_variant = var,
            randomize_scale = 0.0,
            obs_mode = 'pixels',
            obs_image_size = (84, 84),
            arm_config = 'dvrk',
            optics_config = 'dvrk',
        )
        obs, info = env.reset(seed = 0)
        assert info['anatomy_variant'] == var
        assert info['telemetry']['anatomy_variant'] == var

        duct = env.sim.vessel_state(1)['pos']
        art = env.sim.vessel_state(2)['pos']
        stats[var] = (duct, art, obs['joint_state'].copy())
        imgs[var] = obs['images'][0].astype(np.float32)  # endo_left

    # 1. Low parallel duct inserts markedly lower on CBD (~10 mm drop) & slopes steeply upward
    d_classic, a_classic, j_classic = stats['classic']
    d_low, a_low, j_low = stats['low_parallel_duct']
    assert d_low[0, 2] < d_classic[0, 2] - 0.008, 'low_parallel_duct must insert significantly lower on CBD'
    assert (d_low[-1, 2] - d_low[0, 2]) > 0.012, 'low_parallel_duct must ascend steeply to GB neck'

    # 2. Caterpillar artery (Moynihan's hump) plunges anteriorly & inferiorly BELOW the green cystic duct
    d_cat, a_cat, j_cat = stats['caterpillar_artery']
    assert a_classic[7, 2] > d_classic[7, 2] + 0.008, 'classic artery must sit above cystic duct'
    assert a_cat[7, 2] < d_cat[7, 2] - 0.006, 'caterpillar_artery hump must dip below cystic duct mid-zone'
    assert a_cat[7, 1] < d_cat[7, 1] - 0.003, 'caterpillar_artery hump must course anterior to cystic duct'

    # 3. Variant-invariant neutral initial joint pose across non-classic variants (no t=0 proprioceptive leak)
    assert np.allclose(j_low[:20], j_cat[:20], atol = 1e-4)

    # 4. Visually unmistakable in policy-resolution endoscope pixels
    for a_key, b_key in (('classic', 'low_parallel_duct'), ('classic', 'caterpillar_artery'), ('low_parallel_duct', 'caterpillar_artery')):
        mad = float(np.mean(np.abs(imgs[a_key] - imgs[b_key])))
        assert mad > 1.5, f'{a_key} vs {b_key} should be clearly distinct in endoscope RGB (got MAD={mad:.2f})'


def test_append_variant_geometry_and_visual_distinctiveness():
    """Verify retrocecal and pelvic appendectomy variants flip orientation & arterial layout cleanly."""
    imgs = {}
    stats = {}
    for var in ('classic', 'retrocecal', 'pelvic'):
        env = AppendectomyEnv(
            anatomy_variant = var,
            randomize_scale = 0.0,
            obs_mode = 'pixels',
            obs_image_size = (84, 84),
            arm_config = 'dvrk',
            optics_config = 'dvrk',
        )
        obs, info = env.reset(seed = 0)
        assert info['anatomy_variant'] == var
        assert info['telemetry']['anatomy_variant'] == var

        com, tip, _ = env.sim.appendix_pose()
        base = env.sim.vessel_state(1)['pos']
        art = env.sim.vessel_state(2)['pos']
        stats[var] = (com, tip, base, art, obs['joint_state'].copy())
        imgs[var] = obs['images'][0].astype(np.float32)

    com_c, tip_c, base_c, art_c, _ = stats['classic']
    com_r, tip_r, base_r, art_r, j_r = stats['retrocecal']
    com_p, tip_p, base_p, art_p, j_p = stats['pelvic']

    # 1. Retrocecal ascends steeply cranially-posteriorly (12:30 o'clock); pelvic descends inferiorly (5 o'clock)
    assert tip_r[2] > tip_c[2] + 0.025, 'retrocecal tip must ascend markedly superior to classic'
    assert tip_p[2] < tip_c[2] - 0.015, 'pelvic tip must descend markedly inferior to classic'
    assert com_r[1] > com_c[1] and com_r[1] > com_p[1] + 0.002, 'retrocecal body must sit posterior to classic & pelvic'
    assert base_r[7, 1] > base_c[7, 1] + 0.001, 'retrocecal appendiceal base must course posterior to classic'

    # 2. Pelvic flips mesoappendiceal vascularity: appendiceal artery arches SUPERIOR to descending base
    assert art_c[7, 2] < base_c[7, 2] - 0.008, 'classic appendiceal artery lies inferior to base'
    assert art_r[7, 2] < base_r[7, 2] - 0.008, 'retrocecal appendiceal artery lies inferior-lateral to base'
    assert art_p[7, 2] > base_p[7, 2] + 0.010, 'pelvic appendiceal artery must arch superior to descending base'

    # 3. Variant-invariant neutral initial joint pose across retrocecal & pelvic (no t=0 proprioceptive leak)
    assert np.allclose(j_r[:20], j_p[:20], atol = 1e-4)

    # 4. Visually unmistakable in policy-resolution endoscope pixels
    for a_key, b_key in (('classic', 'retrocecal'), ('classic', 'pelvic'), ('retrocecal', 'pelvic')):
        mad = float(np.mean(np.abs(imgs[a_key] - imgs[b_key])))
        assert mad > 3.0, f'{a_key} vs {b_key} should be clearly distinct in endoscope RGB (got MAD={mad:.2f})'


@pytest.mark.parametrize('arm_config', ['nominal', 'dvrk'])
@pytest.mark.parametrize('variant', ['classic', 'low_parallel_duct', 'caterpillar_artery'])
def test_chole_variants_full_zero_bleed_completion(arm_config: str, variant: str):
    env = CholecystectomyEnv(anatomy_variant = variant, arm_config = arm_config, max_steps = 460)
    for seed in (0, 1):
        demo = collect_chole_demo(env, seed = seed)
        m = demo.metrics
        assert demo.is_success, f'chole failed ({arm_config}, {variant}, seed={seed}): {m}'
        assert m['anatomy_variant'] == variant
        assert m['duct_cleanly_divided'] and m['artery_cleanly_divided']
        assert m['blood_loss_ml'] == 0.0 and m['bile_leak_ml'] == 0.0
        assert not m['cbd_injured'] and m['tissue_tears'] == 0


@pytest.mark.parametrize('arm_config', ['nominal', 'dvrk'])
@pytest.mark.parametrize('variant', ['classic', 'retrocecal', 'pelvic'])
def test_append_variants_full_zero_bleed_completion(arm_config: str, variant: str):
    env = AppendectomyEnv(anatomy_variant = variant, arm_config = arm_config, max_steps = 500)
    for seed in (0, 1):
        demo = collect_append_demo(env, seed = seed)
        m = demo.metrics
        assert demo.is_success, f'append failed ({arm_config}, {variant}, seed={seed}): {m}'
        assert m['anatomy_variant'] == variant
        assert m['artery_cleanly_divided'] and m['base_cleanly_divided']
        assert m['appendix_in_bag'] and m['bag_closed']
        assert m['blood_loss_ml'] == 0.0 and m['enteric_leak_ml'] == 0.0
        assert not m['cecum_injured'] and not m['ileocolic_injured'] and m['tissue_tears'] == 0


def test_random_variant_sampling_and_reactive_experts():
    assert set(VALID_CHOLE_VARIANTS) == {'classic', 'low_parallel_duct', 'caterpillar_artery', 'random'}
    assert set(VALID_APPEND_VARIANTS) == {'classic', 'retrocecal', 'pelvic', 'random'}

    chole_env = CholecystectomyEnv(anatomy_variant = 'random', max_steps = 460)
    seen_chole = set()
    for s in range(18):
        _, info = chole_env.reset(seed = s)
        seen_chole.add(info['anatomy_variant'])
    assert seen_chole == {'classic', 'low_parallel_duct', 'caterpillar_artery'}

    append_env = AppendectomyEnv(anatomy_variant = 'random', max_steps = 500)
    seen_append = set()
    for s in range(18):
        _, info = append_env.reset(seed = s)
        seen_append.add(info['anatomy_variant'])
    assert seen_append == {'classic', 'retrocecal', 'pelvic'}

    # Reactive experts complete all new variants cleanly under nominal physics
    for var in ('low_parallel_duct', 'caterpillar_artery'):
        env = CholecystectomyEnv(anatomy_variant = var, max_steps = 460)
        env.reset(seed = 2)
        for _ in range(460):
            act, ph = chole_expert_action(env)
            _, _, term, trunc, info = env.step(act, right_tool = PHASE_TO_RIGHT_TOOL[ph])
            if term or trunc:
                break
        assert info['is_success'] and info['telemetry']['blood_loss_ml'] == 0.0 and not info['telemetry']['cbd_injured']

    for var in ('retrocecal', 'pelvic'):
        env = AppendectomyEnv(anatomy_variant = var, max_steps = 500)
        env.reset(seed = 2)
        for _ in range(500):
            act, ph = append_expert_action(env)
            _, _, term, trunc, info = env.step(act, right_tool = APPEND_PHASE_TO_RIGHT_TOOL[ph])
            if term or trunc:
                break
        assert info['is_success'] and info['telemetry']['blood_loss_ml'] == 0.0 and info['telemetry']['enteric_leak_ml'] == 0.0


def test_cobweb_fascia_elastic_tenting_and_spread_tearing():
    """Verify closed atraumatic insertion tents elastic cobweb fascia (tactile feedback without tearing),
    while spreading jaws tears the cobweb cleanly and updates both segmentation and pixels."""
    from SRT_H.envs.common import quat_rotate

    env = CholecystectomyEnv(
        anatomy_variant = 'low_parallel_duct',
        randomize_scale = 0.0,
        obs_mode = 'pixels',
        obs_image_size = (84, 84),
        include_seg = True,
        arm_config = 'nominal',
        optics_config = 'clinical',
    )
    obs0, info0 = env.reset(seed = 0)
    # Cobweb fascia renders visible SegFiber (class 7) pixels in initial endoscope view
    assert int(np.sum(obs0['segmentation'][0] == 7)) >= 12, 'cobweb fascia should be visible in SegFiber mask'
    n_init = info0['telemetry']['calot_fibers_intact']
    assert n_init == 10

    # Push closed Maryland dissector atraumatically into mid-cobweb: should tent elastically without tearing!
    duct_p = env.sim.vessel_state(1)['pos']
    art_p = env.sim.vessel_state(2)['pos']
    mid_web = 0.5 * (duct_p[7] + art_p[7])
    q_l, q_r = env._inst_quat[0].copy(), env._inst_quat[1].copy()
    p_l = env._inst_pos[0].copy()
    r_off = quat_rotate(q_r, np.array([0.0, 0.0, 0.011]))
    peak_tent_force = 0.0
    for tgt, n_st in ((mid_web + np.array([0.0, -0.008, 0.0]), 8), (mid_web + np.array([0.003, 0.004, 0.0]), 12)):
        p_r0 = env._inst_pos[1].copy()
        p_r1 = tgt - r_off
        for k in range(1, n_st + 1):
            a = k / n_st
            act = env.compute_relative_action((p_l, q_l, 1.0), (p_r0 * (1 - a) + p_r1 * a, q_r, 0.0))
            _, _, _, _, info_t = env.step(act, right_tool = 0)
            peak_tent_force = max(peak_tent_force, float(info_t['telemetry']['right_contact_force']))
    assert info_t['telemetry']['calot_fibers_intact'] == n_init, 'closed insertion should tent cobweb without breaking it'
    assert peak_tent_force > 0.02, f'elastic cobweb tenting should produce measurable tactile force (got {peak_tent_force:.4f} N)'

    # Now spread jaws open inside the tented cobweb -> should cleanly tear cobweb strands!
    p_r_now = env._inst_pos[1].copy()
    for _ in range(4):
        act = env.compute_relative_action((p_l, q_l, 1.0), (p_r_now, q_r, 1.0))
        _, _, _, _, info_after = env.step(act, right_tool = 0)
    assert info_after['telemetry']['calot_fibers_intact'] < n_init
    assert info_after['telemetry']['dissect_spread_breaks'] >= 1

