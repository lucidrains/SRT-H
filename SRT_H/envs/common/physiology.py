"""Shared living surgical physiology configs: diaphragmatic respiration & intact arterial pulsation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

PHYSIOLOGY_CONFIG_LEN = 16


@dataclass(frozen = True)
class PhysiologyConfig:
    """Ventilator respiratory organ motion & perfused arterial systolic pulsation profile."""

    enabled: bool = False

    # Diaphragmatic / ventilator respiratory cycle (Hz) and peak-to-zero excursion (mm)
    resp_freq_hz: float = 0.23
    resp_freq_jitter_hz: float = 0.0
    resp_amp_mm: tuple[float, float, float] = (0.0, 0.0, 0.0)
    resp_amp_jitter_frac: float = 0.0
    randomize_phase: bool = True

    # Cardiac rate (Hz) and intact arterial pulsation parameters (strictly arterial!)
    heart_rate_hz: float = 1.20
    heart_rate_jitter_hz: float = 0.0
    pulse_rad_frac: float = 0.0        # Peak systolic radial distension fraction (e.g. 0.16 = +16%)
    pulse_lat_amp_mm: float = 0.0      # Subtle mechanical transverse systolic throb (mm)
    pulse_wave_speed_m_s: float = 0.65
    pulse_blush_amp: float = 0.0


PHYSIOLOGY_CONFIG_PRESETS: dict[str, PhysiologyConfig] = {
    'off': PhysiologyConfig(
        enabled = False,
    ),
    'gentle': PhysiologyConfig(
        enabled = True,
        resp_freq_hz = 0.22,
        resp_freq_jitter_hz = 0.03,
        resp_amp_mm = (0.6, 1.5, 2.8),
        resp_amp_jitter_frac = 0.15,
        randomize_phase = True,
        heart_rate_hz = 1.15,
        heart_rate_jitter_hz = 0.15,
        pulse_rad_frac = 0.14,
        pulse_lat_amp_mm = 0.22,
        pulse_wave_speed_m_s = 0.65,
        pulse_blush_amp = 0.14,
    ),
    'living': PhysiologyConfig(
        enabled = True,
        resp_freq_hz = 0.24,
        resp_freq_jitter_hz = 0.05,
        resp_amp_mm = (0.9, 2.4, 4.6),
        resp_amp_jitter_frac = 0.20,
        randomize_phase = True,
        heart_rate_hz = 1.22,
        heart_rate_jitter_hz = 0.22,
        pulse_rad_frac = 0.18,
        pulse_lat_amp_mm = 0.34,
        pulse_wave_speed_m_s = 0.65,
        pulse_blush_amp = 0.18,
    ),
    'living_hard': PhysiologyConfig(
        enabled = True,
        resp_freq_hz = 0.27,
        resp_freq_jitter_hz = 0.06,
        resp_amp_mm = (1.4, 3.6, 6.8),
        resp_amp_jitter_frac = 0.22,
        randomize_phase = True,
        heart_rate_hz = 1.32,
        heart_rate_jitter_hz = 0.28,
        pulse_rad_frac = 0.22,
        pulse_lat_amp_mm = 0.45,
        pulse_wave_speed_m_s = 0.60,
        pulse_blush_amp = 0.22,
    ),
}


def resolve_physiology_config(
    physiology_config: str | PhysiologyConfig | None,
) -> PhysiologyConfig:
    if isinstance(physiology_config, PhysiologyConfig):
        return physiology_config
    if physiology_config is None:
        return PHYSIOLOGY_CONFIG_PRESETS['off']
    key = str(physiology_config).strip().lower()
    if key not in PHYSIOLOGY_CONFIG_PRESETS:
        raise ValueError(
            f'unknown physiology_config `{physiology_config}`, expected one of {tuple(PHYSIOLOGY_CONFIG_PRESETS)}'
        )
    return PHYSIOLOGY_CONFIG_PRESETS[key]


def pack_physiology_config(
    cfg: PhysiologyConfig,
    rng: np.random.Generator | None = None,
) -> tuple[bool, int, list[float]]:
    seed = int(rng.integers(1, 2**31 - 1)) if rng is not None else 1337
    r_freq = float(cfg.resp_freq_hz)
    h_freq = float(cfg.heart_rate_hz)
    amp = np.asarray(cfg.resp_amp_mm, dtype = np.float64) * 1e-3
    r_phase = 0.0
    h_phase = 0.0

    if cfg.enabled and rng is not None:
        if cfg.resp_freq_jitter_hz > 0.0:
            r_freq = max(0.08, r_freq + float(rng.uniform(-cfg.resp_freq_jitter_hz, cfg.resp_freq_jitter_hz)))
        if cfg.heart_rate_jitter_hz > 0.0:
            h_freq = max(0.60, h_freq + float(rng.uniform(-cfg.heart_rate_jitter_hz, cfg.heart_rate_jitter_hz)))
        if cfg.resp_amp_jitter_frac > 0.0:
            scale = float(rng.uniform(1.0 - cfg.resp_amp_jitter_frac, 1.0 + cfg.resp_amp_jitter_frac))
            amp = amp * scale
        if cfg.randomize_phase:
            r_phase = float(rng.uniform(0.0, 2.0 * np.pi))
            h_phase = float(rng.uniform(0.0, 2.0 * np.pi))

    vec = [
        r_freq,
        float(amp[0]), float(amp[1]), float(amp[2]),
        r_phase,
        h_freq,
        h_phase,
        float(cfg.pulse_rad_frac),
        float(cfg.pulse_lat_amp_mm * 1e-3),
        float(cfg.pulse_wave_speed_m_s),
        float(cfg.pulse_blush_amp),
        0.0, 0.0, 0.0, 0.0, 0.0,
    ]
    assert len(vec) == PHYSIOLOGY_CONFIG_LEN
    return bool(cfg.enabled), seed, vec


def unpack_physiology_state(raw) -> dict[str, Any]:
    s = np.asarray(raw, dtype = np.float64)
    return {
        'enabled': bool(s[0] > 0.5),
        'resp_disp_m': s[1:4].copy(),
        'resp_disp_mm': float(np.linalg.norm(s[1:4]) * 1000.0),
        'resp_phase': float(s[4]),
        'arterial_pulse': float(s[5]),
        'resp_freq_hz': float(s[6]),
        'heart_rate_hz': float(s[7]),
    }


def configure_sim_physiology(
    sim: Any,
    cfg: PhysiologyConfig,
    rng: np.random.Generator | None = None,
) -> None:
    enabled, seed, vec = pack_physiology_config(cfg, rng)
    sim.set_physiology_config(enabled, seed, vec)
