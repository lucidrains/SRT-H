"""Shared clinical tissue/instrument appearance & domain randomization (DR) configs."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

APPEARANCE_CONFIG_LEN = 16

APPEARANCE_MODE_IDS: dict[str, int] = {
    'textbook': 0,
    'clinical': 1,
    'randomized': 2,
}


@dataclass(frozen = True)
class AppearanceConfig:
    """Visual tissue palette, opaque dissectible fat sheath, and instrument patina profile."""

    mode: str = 'textbook'

    # Clinical realism switches (disabled in 'textbook' for 100% backward compatibility)
    clinical_tools: bool = False        # Matte PEEK EndoWrist housings + steel jaws (no neon sleeves / grasp highlights)
    suture_uniform: bool = False        # Uniform clinical braided/monofilament suture (no rainbow arc-length gradient)
    fat_veil_opacity: float = 0.0       # Opaque dissectible hepatocystic / mesoappendix fat sheath (0..1)
    fat_veil_thickness_m: float = 0.0   # Anterior fat sheath overhang & billow thickness (m)
    lund_node_scale: float = 0.0        # Calot's lymph node of Lund landmark scale (0=off, 1=clinical)
    vessel_confuse: float = 0.0         # 0=textbook contrast, 1=overlapping wet pink/ochre visceral vessel hues

    # Per-episode visual domain randomization amplitudes (active in mode='randomized')
    hue_jitter: float = 0.0
    sat_jitter: float = 0.0
    val_jitter: float = 0.0
    wetness_jitter: float = 0.0
    bump_jitter: float = 0.0
    tex_freq_jitter: float = 0.0

    # Clinical pathology variation (acute inflammation / erythema & fatty hepatic steatosis)
    inflammation: float = 0.0
    steatosis: float = 0.0
    mesh_contrast: float = 1.0

    def __post_init__(self):
        assert self.mode in APPEARANCE_MODE_IDS, (
            f'invalid appearance mode `{self.mode}`, expected one of {tuple(APPEARANCE_MODE_IDS)}'
        )


APPEARANCE_CONFIG_PRESETS: dict[str, AppearanceConfig] = {
    'textbook': AppearanceConfig(
        mode = 'textbook',
        clinical_tools = False,
        suture_uniform = False,
        fat_veil_opacity = 0.0,
        fat_veil_thickness_m = 0.0,
        lund_node_scale = 0.0,
        vessel_confuse = 0.0,
        mesh_contrast = 1.0,
    ),
    'clinical': AppearanceConfig(
        mode = 'clinical',
        clinical_tools = True,
        suture_uniform = True,
        fat_veil_opacity = 0.94,
        fat_veil_thickness_m = 0.0024,
        lund_node_scale = 1.0,
        vessel_confuse = 0.88,
        inflammation = 0.18,
        steatosis = 0.12,
        mesh_contrast = 0.45,
    ),
    'randomized': AppearanceConfig(
        mode = 'randomized',
        clinical_tools = True,
        suture_uniform = True,
        fat_veil_opacity = 0.92,
        fat_veil_thickness_m = 0.0025,
        lund_node_scale = 1.0,
        vessel_confuse = 0.92,
        hue_jitter = 0.13,
        sat_jitter = 0.22,
        val_jitter = 0.12,
        wetness_jitter = 0.26,
        bump_jitter = 0.28,
        tex_freq_jitter = 0.18,
        inflammation = 0.28,
        steatosis = 0.24,
        mesh_contrast = 0.35,
    ),
}


def resolve_appearance_config(
    appearance_config: str | AppearanceConfig | None,
) -> AppearanceConfig:
    if isinstance(appearance_config, AppearanceConfig):
        return appearance_config
    if appearance_config is None:
        return APPEARANCE_CONFIG_PRESETS['textbook']
    key = str(appearance_config).strip().lower()
    if key not in APPEARANCE_CONFIG_PRESETS:
        raise ValueError(
            f'unknown appearance_config `{appearance_config}`, expected one of {tuple(APPEARANCE_CONFIG_PRESETS)}'
        )
    return APPEARANCE_CONFIG_PRESETS[key]


def pack_appearance_config(
    cfg: AppearanceConfig,
    rng: np.random.Generator | None = None,
) -> tuple[int, int, list[float]]:
    mode_id = APPEARANCE_MODE_IDS[cfg.mode]
    seed = int(rng.integers(1, 2**31 - 1)) if rng is not None else 1337
    vec = [
        1.0 if cfg.clinical_tools else 0.0,
        1.0 if cfg.suture_uniform else 0.0,
        float(cfg.fat_veil_opacity),
        float(cfg.fat_veil_thickness_m),
        float(cfg.lund_node_scale),
        float(cfg.vessel_confuse),
        float(cfg.hue_jitter),
        float(cfg.sat_jitter),
        float(cfg.val_jitter),
        float(cfg.wetness_jitter),
        float(cfg.bump_jitter),
        float(cfg.tex_freq_jitter),
        float(cfg.inflammation),
        float(cfg.steatosis),
        float(cfg.mesh_contrast),
        0.0,
    ]
    assert len(vec) == APPEARANCE_CONFIG_LEN
    return mode_id, seed, vec


def configure_sim_appearance(
    sim: Any,
    cfg: AppearanceConfig,
    rng: np.random.Generator | None = None,
) -> None:
    mode_id, seed, vec = pack_appearance_config(cfg, rng)
    sim.set_appearance_config(mode_id, seed, vec)
