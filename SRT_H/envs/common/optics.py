"""Shared endoscopic illumination, shadows/SSAO/bloom/DoF, lens optics, and CMOS sensor configs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from SRT_H.envs.common.dvrk import DvrkArmConfig

OPTICS_CONFIG_LEN = 24


@dataclass(frozen = True)
class OpticsConfig:
    """Physically-based endoscopic illumination, shadows, optics, and CMOS sensor profile."""

    enabled: bool = True

    # Coaxial headlamp screen-space parallax shadows & metric depth SSAO
    shadow_strength: float = 0.52
    shadow_max_dist_m: float = 0.028
    ssao_strength: float = 0.38
    ssao_radius_m: float = 0.0090

    # Wet-tissue specular halation / bloom
    bloom_strength: float = 0.30
    bloom_thresh: float = 188.0

    # Autofocus metric depth-of-field
    dof_strength: float = 0.18
    dof_range_m: float = 0.032

    # Brown-Conrady radial barrel distortion & lateral chromatic aberration
    barrel_k1_scope: float = 0.0
    barrel_k1_wrist: float = 0.0
    barrel_k2: float = 0.0
    chroma_ab: float = 0.0

    # Scope aperture vignette, auto-exposure, smoke haze, lens condensation/blood smudges
    scope_vignette: float = 0.14
    ae_strength: float = 0.0
    ae_target_luma: float = 96.0
    haze_strength: float = 0.0
    smudge_strength: float = 0.0
    smudge_count: int = 0

    # CMOS photon shot & read noise, white-balance & exposure gain
    shot_noise: float = 0.0
    read_noise: float = 0.0
    warm_shift: float = 0.0
    gain_bias: float = 0.0

    # Per-episode photometric & optical tolerance domain randomization (sampled at reset)
    warm_shift_jitter: float = 0.0
    gain_bias_jitter: float = 0.0
    barrel_jitter: float = 0.0


OPTICS_CONFIG_PRESETS: dict[str, OpticsConfig] = {
    'raw': OpticsConfig(
        enabled = False,
        shadow_strength = 0.0,
        ssao_strength = 0.0,
        bloom_strength = 0.0,
        dof_strength = 0.0,
        scope_vignette = 0.0,
    ),
    'clinical': OpticsConfig(
        enabled = True,
        shadow_strength = 0.52,
        shadow_max_dist_m = 0.028,
        ssao_strength = 0.38,
        ssao_radius_m = 0.0090,
        bloom_strength = 0.30,
        bloom_thresh = 188.0,
        dof_strength = 0.18,
        dof_range_m = 0.032,
        barrel_k1_scope = 0.0,
        barrel_k1_wrist = 0.0,
        barrel_k2 = 0.0,
        chroma_ab = 0.0,
        scope_vignette = 0.14,
    ),
    'dvrk': OpticsConfig(
        enabled = True,
        shadow_strength = 0.56,
        shadow_max_dist_m = 0.030,
        ssao_strength = 0.42,
        ssao_radius_m = 0.0095,
        bloom_strength = 0.36,
        bloom_thresh = 184.0,
        dof_strength = 0.30,
        dof_range_m = 0.028,
        barrel_k1_scope = -0.14,
        barrel_k1_wrist = -0.22,
        barrel_k2 = 0.02,
        chroma_ab = 0.0055,
        scope_vignette = 0.24,
        ae_strength = 0.28,
        ae_target_luma = 98.0,
        haze_strength = 0.045,
        smudge_strength = 0.28,
        smudge_count = 3,
        shot_noise = 0.18,
        read_noise = 1.6,
        warm_shift_jitter = 0.045,
        gain_bias_jitter = 0.06,
        barrel_jitter = 0.025,
    ),
    'dvrk_hard': OpticsConfig(
        enabled = True,
        shadow_strength = 0.62,
        shadow_max_dist_m = 0.032,
        ssao_strength = 0.46,
        ssao_radius_m = 0.0100,
        bloom_strength = 0.42,
        bloom_thresh = 180.0,
        dof_strength = 0.42,
        dof_range_m = 0.024,
        barrel_k1_scope = -0.20,
        barrel_k1_wrist = -0.30,
        barrel_k2 = 0.035,
        chroma_ab = 0.0090,
        scope_vignette = 0.34,
        ae_strength = 0.42,
        ae_target_luma = 96.0,
        haze_strength = 0.085,
        smudge_strength = 0.52,
        smudge_count = 5,
        shot_noise = 0.32,
        read_noise = 3.0,
        warm_shift_jitter = 0.08,
        gain_bias_jitter = 0.11,
        barrel_jitter = 0.04,
    ),
}


def resolve_optics_config(
    optics_config: str | OpticsConfig | None,
    arm_cfg: DvrkArmConfig | None = None,
) -> OpticsConfig:
    if isinstance(optics_config, OpticsConfig):
        return optics_config
    if optics_config is None:
        if arm_cfg is not None:
            if arm_cfg.tactile_mode == 'none' or arm_cfg.latency_steps >= 3:
                return OPTICS_CONFIG_PRESETS['dvrk_hard']
            if arm_cfg.has_hysteresis_or_lag or arm_cfg.uses_measured_proprio:
                return OPTICS_CONFIG_PRESETS['dvrk']
        return OPTICS_CONFIG_PRESETS['clinical']
    key = str(optics_config).strip().lower()
    if key not in OPTICS_CONFIG_PRESETS:
        raise ValueError(
            f'unknown optics_config `{optics_config}`, expected one of {tuple(OPTICS_CONFIG_PRESETS.keys())}'
        )
    return OPTICS_CONFIG_PRESETS[key]


def pack_optics_config(
    cfg: OpticsConfig,
    rng: np.random.Generator | None = None,
) -> tuple[bool, int, list[float]]:
    seed = int(rng.integers(1, 2**31 - 1)) if rng is not None else 1337
    warm = cfg.warm_shift
    gain = cfg.gain_bias
    k1_scope = cfg.barrel_k1_scope
    k1_wrist = cfg.barrel_k1_wrist
    if rng is not None:
        if cfg.warm_shift_jitter > 0.0:
            warm += float(rng.uniform(-cfg.warm_shift_jitter, cfg.warm_shift_jitter))
        if cfg.gain_bias_jitter > 0.0:
            gain += float(rng.uniform(-cfg.gain_bias_jitter, cfg.gain_bias_jitter))
        if cfg.barrel_jitter > 0.0:
            dk = float(rng.uniform(-cfg.barrel_jitter, cfg.barrel_jitter))
            if abs(k1_scope) > 1e-6:
                k1_scope += dk
            if abs(k1_wrist) > 1e-6:
                k1_wrist += dk

    vec = [
        float(cfg.shadow_strength),
        float(cfg.shadow_max_dist_m),
        float(cfg.ssao_strength),
        float(cfg.ssao_radius_m),
        float(cfg.bloom_strength),
        float(cfg.bloom_thresh),
        float(cfg.dof_strength),
        float(cfg.dof_range_m),
        float(k1_scope),
        float(k1_wrist),
        float(cfg.barrel_k2),
        float(cfg.chroma_ab),
        float(cfg.scope_vignette),
        float(cfg.ae_strength),
        float(cfg.ae_target_luma),
        float(cfg.haze_strength),
        float(cfg.smudge_strength),
        float(cfg.smudge_count),
        float(cfg.shot_noise),
        float(cfg.read_noise),
        float(warm),
        float(gain),
        0.0,
        0.0,
    ]
    assert len(vec) == OPTICS_CONFIG_LEN
    return bool(cfg.enabled), seed, vec


def configure_sim_optics(
    sim: Any,
    cfg: OpticsConfig,
    rng: np.random.Generator | None = None,
) -> None:
    enabled, seed, vec = pack_optics_config(cfg, rng)
    sim.set_optics_config(enabled, seed, vec)
