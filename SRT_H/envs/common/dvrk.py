"""Shared dVRK PSM & EndoWrist arm configuration, FK/sensor marshaling, and tactile models."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import numpy as np

from SRT_H.envs.common.math3d import quat_normalize

VALID_TACTILE_MODES: tuple[str, ...] = ('ideal', 'noisy_ft', 'motor_current', 'none')


@dataclass(frozen = True)
class DvrkArmConfig:
    """Physical actuator, Trocar RCM, EndoWrist, cable-hysteresis, and sensor fidelity profile."""

    # Trocar Remote Center of Motion (RCM) & 7-DoF EndoWrist kinematics
    rcm_enabled: bool = True
    rcm_jitter_m: float = 0.0
    rcm_cone_max_deg: float = 72.0
    min_insert_m: float = 0.022
    max_insert_m: float = 0.240
    roll_limit_deg: float = 260.0
    wrist_max_bend_deg: float = 78.0

    # Prandtl-Ishlinskii cable play / backlash half-bands
    rcm_backlash_deg: float = 0.0
    insert_backlash_mm: float = 0.0
    roll_backlash_deg: float = 0.0
    wrist_backlash_deg: float = 0.0
    jaw_backlash: float = 0.0

    # Actuator bandwidth lag & discrete control latency
    servo_tau_s: float = 0.0
    latency_steps: int = 0

    # Two-way elastic cannula/tendon compliance under contact wrench
    compliance_pos_mm_per_n: float = 0.22
    compliance_rot_deg_per_nm: float = 2.0
    compliance_max_pos_mm: float = 4.5
    compliance_max_rot_deg: float = 9.0

    # Proximal potentiometer / encoder FK error (static bias + slow drift + noise)
    fk_bias_pos_mm: float = 0.0
    fk_bias_rot_deg: float = 0.0
    fk_drift_pos_mm_s: float = 0.0
    fk_drift_rot_deg_s: float = 0.0
    fk_noise_pos_mm: float = 0.0
    fk_noise_rot_deg: float = 0.0
    fk_jaw_bias: float = 0.0

    # Tactile / force sensor fidelity ('ideal' | 'noisy_ft' | 'motor_current' | 'none')
    tactile_mode: str = 'ideal'
    tactile_noise_scale: float = 1.0
    tactile_bias_scale: float = 1.0

    # Cannula-mounted wrist camera per-episode extrinsic calibration jitter
    wrist_cam_jitter_mm: float = 0.0
    wrist_cam_jitter_deg: float = 0.0

    # Anti-windup tracking radius when integrating relative deltas under lag/backlash
    cmd_lead_max_m: float = 0.016

    def __post_init__(self):
        assert self.tactile_mode in VALID_TACTILE_MODES, (
            f'invalid tactile_mode `{self.tactile_mode}`, expected one of {VALID_TACTILE_MODES}'
        )

    @property
    def has_hysteresis_or_lag(self) -> bool:
        return (
            self.latency_steps > 0
            or self.servo_tau_s > 1e-6
            or self.rcm_backlash_deg > 0.0
            or self.insert_backlash_mm > 0.0
            or self.roll_backlash_deg > 0.0
            or self.wrist_backlash_deg > 0.0
            or self.jaw_backlash > 0.0
            or self.compliance_pos_mm_per_n > 0.35
        )

    @property
    def uses_measured_proprio(self) -> bool:
        return (
            self.has_hysteresis_or_lag
            or self.fk_bias_pos_mm > 0.0
            or self.fk_bias_rot_deg > 0.0
            or self.fk_drift_pos_mm_s > 0.0
            or self.fk_drift_rot_deg_s > 0.0
            or self.fk_noise_pos_mm > 0.0
            or self.fk_noise_rot_deg > 0.0
            or abs(self.fk_jaw_bias) > 0.0
        )


ARM_CONFIG_PRESETS: dict[str, DvrkArmConfig] = {
    'ideal': DvrkArmConfig(
        rcm_enabled = False,
        compliance_pos_mm_per_n = 0.0,
        compliance_rot_deg_per_nm = 0.0,
        compliance_max_pos_mm = 0.0,
        compliance_max_rot_deg = 0.0,
        tactile_mode = 'ideal',
    ),
    'nominal': DvrkArmConfig(
        rcm_enabled = True,
        rcm_jitter_m = 0.0,
        wrist_max_bend_deg = 78.0,
        compliance_pos_mm_per_n = 0.22,
        compliance_rot_deg_per_nm = 2.0,
        tactile_mode = 'ideal',
    ),
    'dvrk': DvrkArmConfig(
        rcm_enabled = True,
        rcm_jitter_m = 0.010,
        wrist_max_bend_deg = 78.0,
        rcm_backlash_deg = 0.35,
        insert_backlash_mm = 0.55,
        roll_backlash_deg = 1.4,
        wrist_backlash_deg = 1.6,
        jaw_backlash = 0.045,
        servo_tau_s = 0.016,
        latency_steps = 2,
        compliance_pos_mm_per_n = 0.85,
        compliance_rot_deg_per_nm = 9.0,
        compliance_max_pos_mm = 5.0,
        compliance_max_rot_deg = 11.0,
        fk_bias_pos_mm = 3.5,
        fk_bias_rot_deg = 2.2,
        fk_drift_pos_mm_s = 0.30,
        fk_drift_rot_deg_s = 0.25,
        fk_noise_pos_mm = 0.15,
        fk_noise_rot_deg = 0.15,
        fk_jaw_bias = 0.03,
        tactile_mode = 'motor_current',
        wrist_cam_jitter_mm = 1.5,
        wrist_cam_jitter_deg = 3.0,
    ),
    'dvrk_hard': DvrkArmConfig(
        rcm_enabled = True,
        rcm_jitter_m = 0.014,
        wrist_max_bend_deg = 75.0,
        rcm_backlash_deg = 0.65,
        insert_backlash_mm = 1.1,
        roll_backlash_deg = 2.4,
        wrist_backlash_deg = 2.8,
        jaw_backlash = 0.08,
        servo_tau_s = 0.024,
        latency_steps = 3,
        compliance_pos_mm_per_n = 1.4,
        compliance_rot_deg_per_nm = 14.0,
        compliance_max_pos_mm = 7.0,
        compliance_max_rot_deg = 14.0,
        fk_bias_pos_mm = 6.0,
        fk_bias_rot_deg = 3.8,
        fk_drift_pos_mm_s = 0.55,
        fk_drift_rot_deg_s = 0.45,
        fk_noise_pos_mm = 0.25,
        fk_noise_rot_deg = 0.25,
        fk_jaw_bias = 0.05,
        tactile_mode = 'none',
        wrist_cam_jitter_mm = 2.5,
        wrist_cam_jitter_deg = 5.0,
    ),
}


def resolve_arm_config(arm_config: str | DvrkArmConfig | None) -> DvrkArmConfig:
    if arm_config is None:
        return ARM_CONFIG_PRESETS['nominal']
    if isinstance(arm_config, DvrkArmConfig):
        return arm_config
    assert arm_config in ARM_CONFIG_PRESETS, (
        f'unknown arm_config `{arm_config}`, expected one of {tuple(ARM_CONFIG_PRESETS)} or DvrkArmConfig'
    )
    return ARM_CONFIG_PRESETS[arm_config]


def pack_arm_config(
    cfg: DvrkArmConfig,
    *,
    rcm_pos: Sequence[float],
    port_axis: Sequence[float],
    fk_bias_pos: Sequence[float] = (0.0, 0.0, 0.0),
    fk_bias_rot: Sequence[float] = (0.0, 0.0, 0.0),
    fk_jaw_bias: float = 0.0,
) -> list[float]:
    """Packs a DvrkArmConfig into the 32-float array expected by Nim `applyDvrkConfig`."""
    d2r = float(np.pi / 180.0)
    return [
        float(rcm_pos[0]), float(rcm_pos[1]), float(rcm_pos[2]),
        float(port_axis[0]), float(port_axis[1]), float(port_axis[2]),
        float(cfg.rcm_cone_max_deg * d2r),
        float(cfg.min_insert_m),
        float(cfg.max_insert_m),
        float(cfg.roll_limit_deg * d2r),
        float(cfg.wrist_max_bend_deg * d2r),
        float(cfg.rcm_backlash_deg * d2r),
        float(cfg.insert_backlash_mm * 1e-3),
        float(cfg.roll_backlash_deg * d2r),
        float(cfg.wrist_backlash_deg * d2r),
        float(cfg.jaw_backlash),
        float(cfg.servo_tau_s),
        float(cfg.compliance_pos_mm_per_n * 1e-3),
        float(cfg.compliance_rot_deg_per_nm * d2r),
        float(cfg.compliance_max_pos_mm * 1e-3),
        float(cfg.compliance_max_rot_deg * d2r),
        float(fk_bias_pos[0]), float(fk_bias_pos[1]), float(fk_bias_pos[2]),
        float(fk_bias_rot[0]), float(fk_bias_rot[1]), float(fk_bias_rot[2]),
        float(cfg.fk_drift_pos_mm_s * 1e-3),
        float(cfg.fk_drift_rot_deg_s * d2r),
        float(cfg.fk_noise_pos_mm * 1e-3),
        float(cfg.fk_noise_rot_deg * d2r),
        float(fk_jaw_bias),
    ]


def unpack_arm_state(raw) -> dict[str, Any]:
    """Unpacks the 35-float array exported by Nim `get_arm_state`."""
    s = np.asarray(raw, dtype = np.float64)
    enc_pos = s[32:35].copy() if len(s) >= 35 else s[17:20].copy()
    return {
        'joints': s[0:7].copy(),
        'rcm_pos': s[7:10].copy(),
        'shaft_dir': s[10:13].copy(),
        'cannula_quat': quat_normalize(s[13:17]),
        'measured_pos': s[17:20].copy(),
        'measured_quat': quat_normalize(s[20:24]),
        'measured_jaw': float(s[24]),
        'wrist_bend_rad': float(s[25]),
        'wrist_bend_deg': float(np.rad2deg(s[25])),
        'insertion_m': float(s[26]),
        'insertion_mm': float(s[26] * 1000.0),
        'backlash_err_mm': float(s[27]),
        'compliance_defl_mm': float(s[28]),
        'compliance_disp': s[29:32].copy(),
        'encoder_pos': enc_pos,
    }


def build_arm_telemetry(d0: dict[str, Any], d1: dict[str, Any]) -> dict[str, float]:
    """Uniform bimanual dVRK arm kinematic & sensor-error diagnostics for env info dicts."""
    fk0 = float(np.linalg.norm(d0['measured_pos'] - d0['pos']) * 1000.0) if 'measured_pos' in d0 else 0.0
    fk1 = float(np.linalg.norm(d1['measured_pos'] - d1['pos']) * 1000.0) if 'measured_pos' in d1 else 0.0
    return {
        'left_wrist_bend_deg': float(d0.get('wrist_bend_deg', 0.0)),
        'right_wrist_bend_deg': float(d1.get('wrist_bend_deg', 0.0)),
        'left_insertion_mm': float(d0.get('insertion_mm', 0.0)),
        'right_insertion_mm': float(d1.get('insertion_mm', 0.0)),
        'left_backlash_err_mm': float(d0.get('backlash_err_mm', 0.0)),
        'right_backlash_err_mm': float(d1.get('backlash_err_mm', 0.0)),
        'left_compliance_defl_mm': float(d0.get('compliance_defl_mm', 0.0)),
        'right_compliance_defl_mm': float(d1.get('compliance_defl_mm', 0.0)),
        'left_fk_err_mm': fk0,
        'right_fk_err_mm': fk1,
    }


def configure_sim_arms(
    sim: Any,
    default_ports: Sequence[tuple[Sequence[float], Sequence[float]]],
    arm_cfg: DvrkArmConfig,
    rng: np.random.Generator,
    *,
    anatomy_offset: Sequence[float] = (0.0, 0.0, 0.0),
) -> list[dict[str, np.ndarray]]:
    """Samples per-episode trocar jitter, FK homing bias, and wrist-cam extrinsics for both arms."""
    off = np.asarray(anatomy_offset, dtype = np.float64)
    cam_jitters: list[dict[str, np.ndarray]] = []
    d2r = float(np.pi / 180.0)

    for arm in (0, 1):
        base_rcm, base_ax = default_ports[arm]
        rcm = np.asarray(base_rcm, dtype = np.float64) + off
        if arm_cfg.rcm_jitter_m > 0.0:
            rcm = rcm + rng.uniform(-arm_cfg.rcm_jitter_m, arm_cfg.rcm_jitter_m, size = 3)

        fk_bp = (
            rng.normal(0.0, arm_cfg.fk_bias_pos_mm * 1e-3 / np.sqrt(3.0), size = 3)
            if arm_cfg.fk_bias_pos_mm > 0.0
            else np.zeros(3)
        )
        fk_br = (
            rng.normal(0.0, arm_cfg.fk_bias_rot_deg * d2r / np.sqrt(3.0), size = 3)
            if arm_cfg.fk_bias_rot_deg > 0.0
            else np.zeros(3)
        )
        fk_jb = float(rng.uniform(-arm_cfg.fk_jaw_bias, arm_cfg.fk_jaw_bias)) if arm_cfg.fk_jaw_bias > 0.0 else 0.0
        arm_seed = int(rng.integers(1, 2**31 - 1))

        sim.set_arm_config(
            arm,
            rcm_enabled = arm_cfg.rcm_enabled,
            latency_steps = arm_cfg.latency_steps,
            rng_seed = arm_seed,
            packed_cfg = pack_arm_config(
                arm_cfg,
                rcm_pos = rcm,
                port_axis = base_ax,
                fk_bias_pos = fk_bp,
                fk_bias_rot = fk_br,
                fk_jaw_bias = fk_jb,
            ),
        )

        cj_pos = (
            rng.uniform(-arm_cfg.wrist_cam_jitter_mm * 1e-3, arm_cfg.wrist_cam_jitter_mm * 1e-3, size = 3)
            if arm_cfg.wrist_cam_jitter_mm > 0.0
            else np.zeros(3)
        )
        cj_rot = (
            rng.uniform(-arm_cfg.wrist_cam_jitter_deg * d2r, arm_cfg.wrist_cam_jitter_deg * d2r, size = 3)
            if arm_cfg.wrist_cam_jitter_deg > 0.0
            else np.zeros(3)
        )
        cam_jitters.append({'pos': cj_pos, 'rot': cj_rot})

    return cam_jitters


def sync_commanded_poses(
    cmd_pos: list[np.ndarray],
    cmd_quat: list[np.ndarray],
    inst_states: Sequence[dict[str, Any]],
    arm_cfg: DvrkArmConfig,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Updates commanded pose anchors with anti-windup under cable lag/backlash.

    Crucially, when realistic actuator hysteresis/lag or encoder-side proprioception is enabled,
    anti-windup anchors strictly on proximal motor-encoder FK (`encoder_pos`, pre-backlash &
    pre-compliance) rather than the unobservable true deflected distal tip pose (`pos`),
    preventing oracle tissue-deflection/backlash leakage into the controller setpoint.
    """
    if not arm_cfg.has_hysteresis_or_lag:
        if arm_cfg.uses_measured_proprio:
            return (
                [
                    inst_states[0].get('encoder_pos', inst_states[0]['pos']).copy(),
                    inst_states[1].get('encoder_pos', inst_states[1]['pos']).copy(),
                ],
                [inst_states[0]['quat'].copy(), inst_states[1]['quat'].copy()],
            )
        return (
            [inst_states[0]['pos'].copy(), inst_states[1]['pos'].copy()],
            [inst_states[0]['quat'].copy(), inst_states[1]['quat'].copy()],
        )

    out_p, out_q = [], []
    max_lead = max(0.004, float(arm_cfg.cmd_lead_max_m))
    for arm in (0, 1):
        # Anchor strictly on proximal motor-side encoder FK (zero distal backlash / compliance oracle leak!)
        anchor_p = inst_states[arm].get('encoder_pos', inst_states[arm].get('measured_pos', inst_states[arm]['pos']))
        diff = cmd_pos[arm] - anchor_p
        dn = float(np.linalg.norm(diff))
        clamped_p = anchor_p + diff * (max_lead / dn) if dn > max_lead else cmd_pos[arm].copy()
        out_p.append(clamped_p)
        out_q.append(quat_normalize(cmd_quat[arm]))
    return out_p, out_q


class TactileSensorModel:
    """Stateful realistic force/tactile sensor model for 18-D bimanual observations."""

    def __init__(self, cfg: DvrkArmConfig):
        self.cfg = cfg
        self._rng = np.random.default_rng(0)
        self._filt = np.zeros(18, dtype = np.float64)
        self._bias = np.zeros(18, dtype = np.float64)
        self._drift = np.zeros(18, dtype = np.float64)

    def reset(self, rng: np.random.Generator):
        seed = int(rng.integers(1, 2**31 - 1))
        self._rng = np.random.default_rng(seed)
        self._filt.fill(0.0)
        self._drift.fill(0.0)
        self._bias.fill(0.0)

        mode = self.cfg.tactile_mode
        bs = float(self.cfg.tactile_bias_scale)
        if mode == 'motor_current':
            for arm in (0, 1):
                off = arm * 9
                self._bias[off + 0:off + 3] = self._rng.normal(0.0, 0.18 * bs, size = 3)
                self._bias[off + 3:off + 6] = self._rng.normal(0.0, 0.008 * bs, size = 3)
                self._bias[off + 6:off + 8] = self._rng.normal(0.0, 0.12 * bs, size = 2)
        elif mode == 'noisy_ft':
            for arm in (0, 1):
                off = arm * 9
                self._bias[off + 0:off + 3] = self._rng.normal(0.0, 0.06 * bs, size = 3)
                self._bias[off + 3:off + 6] = self._rng.normal(0.0, 0.003 * bs, size = 3)
                self._bias[off + 6:off + 9] = self._rng.normal(0.0, 0.04 * bs, size = 3)

    def read(self, raw_tactile: np.ndarray) -> np.ndarray:
        mode = self.cfg.tactile_mode
        if mode == 'ideal':
            return np.asarray(raw_tactile, dtype = np.float32)
        if mode == 'none':
            return np.zeros(18, dtype = np.float32)

        x = np.asarray(raw_tactile, dtype = np.float64).reshape(18).copy()
        ns = float(self.cfg.tactile_noise_scale)

        if mode == 'motor_current':
            # Proximal cable friction masks delicate contacts (<0.18 N), zero distal jaw shear
            for arm in (0, 1):
                off = arm * 9
                f = x[off + 0:off + 3]
                fn = float(np.linalg.norm(f))
                x[off + 0:off + 3] = f * max(0.0, (fn - 0.18) / max(fn, 1e-9))
                t = x[off + 3:off + 6]
                tn = float(np.linalg.norm(t))
                x[off + 3:off + 6] = t * max(0.0, (tn - 0.004) / max(tn, 1e-9))
                x[off + 6] = max(0.0, x[off + 6] - 0.15)
                x[off + 7] = max(0.0, x[off + 7] - 0.15)
                x[off + 8] = 0.0  # jaw shear is unobservable from proximal motor currents

            self._filt = self._filt + 0.28 * (x - self._filt)
            self._drift = np.clip(self._drift + self._rng.normal(0.0, 0.002 * ns, size = 18), -0.25, 0.25)
            noise = np.zeros(18, dtype = np.float64)
            for arm in (0, 1):
                off = arm * 9
                noise[off + 0:off + 3] = self._rng.normal(0.0, 0.10 * ns, size = 3)
                noise[off + 3:off + 6] = self._rng.normal(0.0, 0.005 * ns, size = 3)
                noise[off + 6:off + 8] = self._rng.normal(0.0, 0.08 * ns, size = 2)
            out = self._filt + self._bias + self._drift + noise
            for arm in (0, 1):
                off = arm * 9
                out[off + 6:off + 8] = np.maximum(0.0, out[off + 6:off + 8])
                out[off + 8] = 0.0
            return out.astype(np.float32)

        # 'noisy_ft': instrumented wrist F/T + jaw tactile sensor
        self._filt = self._filt + 0.65 * (x - self._filt)
        self._drift = np.clip(self._drift + self._rng.normal(0.0, 0.0008 * ns, size = 18), -0.10, 0.10)
        noise = np.zeros(18, dtype = np.float64)
        for arm in (0, 1):
            off = arm * 9
            noise[off + 0:off + 3] = self._rng.normal(0.0, 0.035 * ns, size = 3)
            noise[off + 3:off + 6] = self._rng.normal(0.0, 0.002 * ns, size = 3)
            noise[off + 6:off + 9] = self._rng.normal(0.0, 0.030 * ns, size = 3)
        out = self._filt + self._bias + self._drift + noise
        for arm in (0, 1):
            off = arm * 9
            out[off + 6:off + 9] = np.maximum(0.0, out[off + 6:off + 9])
        return out.astype(np.float32)
