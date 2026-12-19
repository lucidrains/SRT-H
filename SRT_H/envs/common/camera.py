"""Shared pinhole camera, Nim render marshaling, visuomotor observation spaces, and HUD utilities."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np
from gymnasium import spaces
from PIL import Image, ImageDraw

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

# semantic segmentation IDs (kept in sync with SRT_H/envs/nim/render.nim)

SEG_BACKGROUND = 0
SEG_ORGAN_0 = 1
SEG_ORGAN_1 = 2
SEG_ORGAN_2 = 3
SEG_VESSEL_0 = 4
SEG_VESSEL_1 = 5
SEG_VESSEL_2 = 6
SEG_FIBER = 7
SEG_FASTENER = 8
SEG_BAG_OR_NEEDLE = 9
SEG_SUTURE = 10
SEG_TOOL_LEFT = 11
SEG_TOOL_RIGHT = 12
SEG_BLOOD = 13
SEG_BILE_ENTERIC = 14
SEG_SMOKE = 15
SEG_MESH = 16
SEG_MEMBRANE = 17
SEG_NERVE = 18

SEG_NAMES: dict[int, str] = {
    SEG_BACKGROUND: 'background',
    SEG_ORGAN_0: 'organ_0',
    SEG_ORGAN_1: 'organ_1',
    SEG_ORGAN_2: 'organ_2',
    SEG_VESSEL_0: 'vessel_0',
    SEG_VESSEL_1: 'vessel_1',
    SEG_VESSEL_2: 'vessel_2',
    SEG_FIBER: 'fiber',
    SEG_FASTENER: 'fastener',
    SEG_BAG_OR_NEEDLE: 'bag_or_needle',
    SEG_SUTURE: 'suture',
    SEG_TOOL_LEFT: 'tool_left',
    SEG_TOOL_RIGHT: 'tool_right',
    SEG_BLOOD: 'blood',
    SEG_BILE_ENTERIC: 'bile_enteric',
    SEG_SMOKE: 'smoke',
    SEG_MESH: 'mesh',
    SEG_MEMBRANE: 'membrane',
    SEG_NERVE: 'nerve',
}

SRT_CAMERA_NAMES: tuple[str, ...] = ('endo_left', 'endo_right', 'wrist_left', 'wrist_right')
VALID_OBS_MODES: tuple[str, ...] = ('state', 'pixels', 'state_pixels')

# camera geometry

@dataclass
class CameraSpec:
    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray | None = None
    fov_deg: float = 42.0
    width: int = 384
    height: int = 288
    name: str = 'endoscope'

    def __post_init__(self):
        self.eye = np.asarray(self.eye, dtype = np.float64)
        self.target = np.asarray(self.target, dtype = np.float64)
        self.up = np.asarray(default(self.up, (0.0, 0.0, 1.0)), dtype = np.float64)

def camera_basis(cam: CameraSpec):
    fwd = cam.target - cam.eye
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    right = np.cross(fwd, cam.up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        rn = np.linalg.norm(right)
    right /= max(rn, 1e-9)
    return right, np.cross(right, fwd), fwd

def project_points(pts: np.ndarray, cam: CameraSpec):
    right, up, fwd = camera_basis(cam)
    rel = pts - cam.eye[None, :]
    x_c, y_c, z_c = rel @ right, rel @ up, rel @ fwd
    f = 0.5 * cam.height / np.tan(np.deg2rad(cam.fov_deg) * 0.5)
    z_safe = np.maximum(z_c, 1e-4)
    u = cam.width * 0.5 + f * (x_c / z_safe)
    v = cam.height * 0.5 - f * (y_c / z_safe)
    return u, v, z_c, f

def wrist_camera(
    inst: dict,
    *,
    width: int,
    height: int,
    name: str,
    fov_deg: float = 56.0,
    back_dist: float = 0.024,
    offset: tuple[float, float, float] = (0.0, -0.016, 0.011),
    radial_up: float = 0.0110,
    look_ahead: float = 0.012,
    mount: str = 'cannula',
    calib_jitter: dict[str, np.ndarray] | None = None,
) -> CameraSpec:
    """Rigid cannula-mounted wrist camera looking past the EndoWrist clevis onto the articulating jaws.

    When `inst` provides `cannula_quat` and `shaft_dir` (and `mount == 'cannula'`), the camera is
    fixed in the zero-roll trocar cannula frame: the shaft stays anchored at the bottom of the image
    while distal wrist pitch/yaw/roll visibly swings the jaws inside the field of view (matching dVRK SRT-H).
    """
    clevis = np.asarray(inst['pos'], dtype = np.float64)
    if mount == 'cannula' and 'cannula_quat' in inst and 'shaft_dir' in inst:
        from SRT_H.envs.common.math3d import quat_to_rotmat

        R_can = quat_to_rotmat(inst['cannula_quat'])
        s_dir = R_can[:, 2]
        can_up = R_can[:, 1]
        local_eye = np.array([0.0, float(radial_up), -float(back_dist)], dtype = np.float64)
        local_tgt = np.array([0.0, 0.0, float(look_ahead)], dtype = np.float64)
        if exists(calib_jitter):
            jp = np.asarray(calib_jitter.get('pos', np.zeros(3)), dtype = np.float64)
            jr = np.asarray(calib_jitter.get('rot', np.zeros(3)), dtype = np.float64)
            local_eye = local_eye + jp
            ang = float(np.linalg.norm(jr))
            if ang > 1e-8:
                from SRT_H.envs.common.math3d import quat_from_axis_angle, quat_rotate
                q_j = quat_from_axis_angle(jr / ang, ang)
                look_vec = quat_rotate(q_j, local_tgt - local_eye)
                local_tgt = local_eye + look_vec
                can_up = R_can @ quat_rotate(q_j, np.array([0.0, 1.0, 0.0]))
        eye = clevis + R_can @ local_eye
        target = clevis + R_can @ local_tgt
        return CameraSpec(eye, target, up = can_up, fov_deg = fov_deg, width = width, height = height, name = name)

    tip = np.asarray(inst['tip'], dtype = np.float64)
    back = np.asarray(inst.get('back', inst['pos']), dtype = np.float64)
    axis = tip - back
    an = float(np.linalg.norm(axis))
    axis = axis / an if an > 1e-6 else np.array([0.0, 1.0, 0.0])
    eye = tip - axis * back_dist + np.asarray(offset, dtype = np.float64)
    return CameraSpec(eye, tip + axis * 0.008, fov_deg = fov_deg, width = width, height = height, name = name)


# Dynamic 4-DoF da Vinci Stereo Endoscope Camera Manipulator (ECM) rig

@dataclass(frozen = True)
class EcmConfig:
    """Per-episode randomized & drifting 4-DoF stereo Endoscope Camera Manipulator (ECM) profile."""

    enabled: bool = False
    pos_jitter_m: float = 0.0          # Per-episode ECM trocar eye XYZ offset (m)
    target_jitter_m: float = 0.0       # Per-episode look-at target offset (m)
    roll_jitter_deg: float = 0.0       # 30-deg laparoscope horizon roll angle jitter (deg)
    zoom_jitter_frac: float = 0.0      # Working-distance insertion zoom scale (+/- frac)
    fov_jitter_deg: float = 0.0        # Endoscope optical FOV calibration tolerance (deg)
    baseline_jitter_m: float = 0.0     # Stereo inter-pupillary baseline tolerance (m)
    drift_pos_mm: float = 0.0          # Intraoperative slow assistant / breathing ECM drift (mm)
    drift_roll_deg: float = 0.0        # Intraoperative slow horizon roll drift (deg)
    drift_freq_hz: float = 0.07        # Slow intraoperative ECM drift frequency (Hz)
    follow_midpoint_gain: float = 0.0  # Optional smooth assistant re-centering toward active bimanual midpoint


ECM_CONFIG_PRESETS: dict[str, EcmConfig] = {
    'fixed': EcmConfig(enabled = False),
    'dvrk': EcmConfig(
        enabled = True,
        pos_jitter_m = 0.014,
        target_jitter_m = 0.006,
        roll_jitter_deg = 18.0,
        zoom_jitter_frac = 0.12,
        fov_jitter_deg = 3.0,
        baseline_jitter_m = 0.0010,
        drift_pos_mm = 2.5,
        drift_roll_deg = 2.5,
        drift_freq_hz = 0.07,
    ),
    'dvrk_hard': EcmConfig(
        enabled = True,
        pos_jitter_m = 0.022,
        target_jitter_m = 0.010,
        roll_jitter_deg = 28.0,
        zoom_jitter_frac = 0.18,
        fov_jitter_deg = 5.0,
        baseline_jitter_m = 0.0015,
        drift_pos_mm = 4.5,
        drift_roll_deg = 4.5,
        drift_freq_hz = 0.09,
    ),
}


def resolve_ecm_config(ecm_config: str | EcmConfig | None) -> EcmConfig:
    if isinstance(ecm_config, EcmConfig):
        return ecm_config
    if ecm_config is None:
        return ECM_CONFIG_PRESETS['fixed']
    key = str(ecm_config).strip().lower()
    if key not in ECM_CONFIG_PRESETS:
        raise ValueError(f'unknown ecm_config `{ecm_config}`, expected one of {tuple(ECM_CONFIG_PRESETS)}')
    return ECM_CONFIG_PRESETS[key]


class EcmRig:
    """Stateful deterministic 4-DoF stereo laparoscope ECM rig with horizon roll, zoom, and drift.

    When `cfg.enabled=False` ('fixed'), reproduces exact nominal fixed world stereo cameras to machine precision.
    Exposes live `frame_rotmat()` (`R_wc = [right, cam_up, fwd]`) and `frame_origin()` for camera-frame actions
    and proprioception.
    """

    def __init__(
        self,
        nominal_eye: Sequence[float],
        nominal_target: Sequence[float],
        *,
        baseline_m: float = 0.010,
        fov_deg: float = 44.0,
        nominal_up: Sequence[float] = (0.0, 0.0, 1.0),
        cfg: EcmConfig | None = None,
    ):
        self.nominal_eye = np.asarray(nominal_eye, dtype = np.float64).reshape(3)
        self.nominal_target = np.asarray(nominal_target, dtype = np.float64).reshape(3)
        self.nominal_up = np.asarray(nominal_up, dtype = np.float64).reshape(3)
        self.nominal_baseline_m = float(baseline_m)
        self.nominal_fov_deg = float(fov_deg)
        self.cfg = cfg if cfg is not None else ECM_CONFIG_PRESETS['fixed']

        self._base_eye = self.nominal_eye.copy()
        self._base_target = self.nominal_target.copy()
        self._base_roll_rad = 0.0
        self._baseline_m = self.nominal_baseline_m
        self._fov_deg = self.nominal_fov_deg
        self._drift_phase = np.zeros(4, dtype = np.float64)
        self._follow_offset = np.zeros(3, dtype = np.float64)

        self.eye = self.nominal_eye.copy()
        self.target = self.nominal_target.copy()
        self.up = self.nominal_up.copy()
        self.roll_rad = 0.0
        self._R_wc = np.eye(3, dtype = np.float64)
        self._recompute_basis()

    def _recompute_basis(self):
        fwd = self.target - self.eye
        fwd /= max(float(np.linalg.norm(fwd)), 1e-9)
        up0 = self.nominal_up
        right0 = np.cross(fwd, up0)
        rn = float(np.linalg.norm(right0))
        if rn < 1e-6:
            right0 = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
            rn = float(np.linalg.norm(right0))
        right0 /= max(rn, 1e-9)
        cam_up0 = np.cross(right0, fwd)

        c, s = float(np.cos(self.roll_rad)), float(np.sin(self.roll_rad))
        right = right0 * c + cam_up0 * s
        cam_up = -right0 * s + cam_up0 * c
        self.up = cam_up
        self._R_wc = np.column_stack([right, cam_up, fwd])

    def reset(
        self,
        rng: np.random.Generator | None = None,
        *,
        anatomy_offset: Sequence[float] = (0.0, 0.0, 0.0),
    ):
        self._follow_offset = np.zeros(3, dtype = np.float64)
        if not self.cfg.enabled or rng is None:
            self._base_eye = self.nominal_eye.copy()
            self._base_target = self.nominal_target.copy()
            self._base_roll_rad = 0.0
            self._baseline_m = self.nominal_baseline_m
            self._fov_deg = self.nominal_fov_deg
            self._drift_phase = np.zeros(4, dtype = np.float64)
        else:
            off = np.asarray(anatomy_offset, dtype = np.float64).reshape(3)
            tgt = self.nominal_target + off
            if self.cfg.target_jitter_m > 0.0:
                tgt = tgt + rng.uniform(-self.cfg.target_jitter_m, self.cfg.target_jitter_m, size = 3)
            rel_eye = self.nominal_eye - self.nominal_target
            if self.cfg.zoom_jitter_frac > 0.0:
                zoom = float(rng.uniform(1.0 - self.cfg.zoom_jitter_frac, 1.0 + self.cfg.zoom_jitter_frac))
                rel_eye = rel_eye * zoom
            eye = tgt + rel_eye
            if self.cfg.pos_jitter_m > 0.0:
                eye = eye + rng.uniform(-self.cfg.pos_jitter_m, self.cfg.pos_jitter_m, size = 3)
            self._base_eye = eye
            self._base_target = tgt
            self._base_roll_rad = float(np.deg2rad(rng.uniform(-self.cfg.roll_jitter_deg, self.cfg.roll_jitter_deg)))
            self._baseline_m = max(
                0.004,
                self.nominal_baseline_m + float(rng.uniform(-self.cfg.baseline_jitter_m, self.cfg.baseline_jitter_m)),
            )
            self._fov_deg = float(np.clip(
                self.nominal_fov_deg + float(rng.uniform(-self.cfg.fov_jitter_deg, self.cfg.fov_jitter_deg)),
                26.0, 70.0,
            ))
            self._drift_phase = rng.uniform(0.0, 2.0 * np.pi, size = 4)

        self.step(0.0)

    def step(self, sim_time: float, focus_point: np.ndarray | None = None):
        if not self.cfg.enabled:
            self.eye = self._base_eye.copy()
            self.target = self._base_target.copy()
            self.roll_rad = 0.0
            self._recompute_basis()
            return

        t = float(sim_time)
        w = 2.0 * np.pi * float(self.cfg.drift_freq_hz)
        ramp = min(1.0, t / 0.25) if t > 0.0 else 0.0
        amp_m = float(self.cfg.drift_pos_mm) * 1e-3 * ramp
        d_eye = np.array([
            np.sin(w * t + self._drift_phase[0]),
            0.55 * np.sin(w * 0.83 * t + self._drift_phase[1]),
            0.85 * np.sin(w * 1.17 * t + self._drift_phase[2]),
        ], dtype = np.float64) * amp_m
        d_roll = float(np.deg2rad(self.cfg.drift_roll_deg)) * ramp * float(np.sin(w * 0.91 * t + self._drift_phase[3]))

        if focus_point is not None and self.cfg.follow_midpoint_gain > 0.0:
            fp = np.asarray(focus_point, dtype = np.float64).reshape(3)
            desired_off = np.clip(fp - self._base_target, -0.015, 0.015) * float(self.cfg.follow_midpoint_gain)
            self._follow_offset = self._follow_offset + 0.05 * (desired_off - self._follow_offset)

        self.eye = self._base_eye + d_eye
        self.target = self._base_target + self._follow_offset + d_eye * 0.20
        self.roll_rad = self._base_roll_rad + d_roll
        self._recompute_basis()

    def frame_rotmat(self) -> np.ndarray:
        """3x3 orthonormal camera-to-world rotation matrix `R_wc = [right, cam_up, fwd]`."""
        return self._R_wc.copy()

    def frame_origin(self) -> np.ndarray:
        return self.eye.copy()

    def frame_tuple(self) -> tuple[np.ndarray, np.ndarray]:
        return self._R_wc.copy(), self.eye.copy()

    def stereo_cameras(
        self,
        width: int,
        height: int,
        *,
        left_name: str = 'Endoscope Left',
        right_name: str = 'Endoscope Right',
    ) -> tuple[CameraSpec, CameraSpec]:
        right = self._R_wc[:, 0]
        half_b = 0.5 * self._baseline_m
        cam_l = CameraSpec(
            self.eye - right * half_b, self.target, up = self.up,
            fov_deg = self._fov_deg, width = width, height = height, name = left_name,
        )
        cam_r = CameraSpec(
            self.eye + right * half_b, self.target, up = self.up,
            fov_deg = self._fov_deg, width = width, height = height, name = right_name,
        )
        return cam_l, cam_r

    def mono_camera(self, width: int, height: int, *, name: str = 'Laparoscope Main') -> CameraSpec:
        return CameraSpec(
            self.eye, self.target, up = self.up,
            fov_deg = self._fov_deg, width = width, height = height, name = name,
        )

    def telemetry(self) -> dict[str, Any]:
        return {
            'enabled': bool(self.cfg.enabled),
            'eye': self.eye.copy(),
            'target': self.target.copy(),
            'roll_deg': float(np.rad2deg(self.roll_rad)),
            'fov_deg': float(self._fov_deg),
            'baseline_mm': float(self._baseline_m * 1000.0),
            'R_wc': self._R_wc.copy(),
        }

# native Nim render marshaling

def pack_camera_specs(cams: Sequence[CameraSpec]) -> list[float]:
    return [
        val
        for c in cams
        for val in (*map(float, c.eye), *map(float, c.target), *map(float, c.up), float(c.fov_deg))
    ]

def unpack_render_buffers(
    rgb_bytes: bytes,
    depth_bytes: bytes,
    seg_bytes: bytes,
    *,
    height: int,
    width: int,
    n_cams: int | None = None,
    include_depth: bool = False,
    include_seg: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    prefix = (n_cams,) if exists(n_cams) else ()
    rgb = np.frombuffer(rgb_bytes, dtype = np.uint8).reshape(*prefix, height, width, 3).copy()
    if not (include_depth or include_seg):
        return rgb

    out: dict[str, np.ndarray] = {'rgb': rgb}
    if include_depth:
        out['depth'] = np.frombuffer(depth_bytes, dtype = np.float32).reshape(*prefix, height, width).copy()
    if include_seg:
        out['seg'] = np.frombuffer(seg_bytes, dtype = np.uint8).reshape(*prefix, height, width).copy()
    return out

def render_nim_camera(
    core: Any,
    handle: int,
    cam: CameraSpec,
    *extra_args: Any,
    include_depth: bool = False,
    include_seg: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    need_extra = include_depth or include_seg
    rgb_b, depth_b, seg_b = core.render_camera(
        handle,
        *map(float, cam.eye), *map(float, cam.target), *map(float, cam.up),
        float(cam.fov_deg), int(cam.width), int(cam.height),
        *extra_args, bool(need_extra),
    )
    return unpack_render_buffers(
        rgb_b, depth_b, seg_b,
        height = cam.height, width = cam.width,
        include_depth = include_depth, include_seg = include_seg,
    )

def render_nim_cameras(
    core: Any,
    handle: int,
    cams: Sequence[CameraSpec],
    *extra_args: Any,
    include_depth: bool = False,
    include_seg: bool = False,
) -> np.ndarray | dict[str, np.ndarray]:
    assert len(cams) > 0, 'pass at least one CameraSpec'
    w, h = int(cams[0].width), int(cams[0].height)
    assert all(c.width == w and c.height == h for c in cams), 'batched cameras must share (width, height)'

    need_extra = include_depth or include_seg
    rgb_b, depth_b, seg_b = core.render_cameras(
        handle, pack_camera_specs(cams), w, h, *extra_args, bool(need_extra),
    )
    return unpack_render_buffers(
        rgb_b, depth_b, seg_b,
        height = h, width = w, n_cams = len(cams),
        include_depth = include_depth, include_seg = include_seg,
    )

# visuomotor gym env helpers

def build_obs_space(
    joint_dim: int,
    tactile_dim: int,
    *,
    obs_mode: str,
    obs_image_size: tuple[int, int],
    num_views: int,
    include_depth: bool = False,
    include_seg: bool = False,
) -> spaces.Dict:
    obs_spaces: dict[str, spaces.Space] = {
        'joint_state': spaces.Box(-np.inf, np.inf, shape = (joint_dim,), dtype = np.float32),
        'tactile': spaces.Box(-np.inf, np.inf, shape = (tactile_dim,), dtype = np.float32),
    }
    if obs_mode in ('pixels', 'state_pixels'):
        w, h = obs_image_size
        obs_spaces['images'] = spaces.Box(0, 255, shape = (num_views, h, w, 3), dtype = np.uint8)
        if include_depth:
            obs_spaces['depth'] = spaces.Box(0.0, np.inf, shape = (num_views, h, w), dtype = np.float32)
        if include_seg:
            obs_spaces['segmentation'] = spaces.Box(0, 255, shape = (num_views, h, w), dtype = np.uint8)
    return spaces.Dict(obs_spaces)

def render_obs_views(
    sim: Any,
    cameras: Mapping[str, CameraSpec],
    camera_names: Sequence[str],
    *,
    include_depth: bool = False,
    include_seg: bool = False,
    **render_kwargs: Any,
) -> dict[str, np.ndarray]:
    res = sim.render_cameras(
        [cameras[name] for name in camera_names],
        include_depth = include_depth,
        include_seg = include_seg,
        **render_kwargs,
    )
    if not isinstance(res, dict):
        return {'images': res}

    out = {'images': res['rgb']}
    if include_depth:
        out['depth'] = res['depth']
    if include_seg:
        out['segmentation'] = res['seg']
    return out

# HUD & 2x2 quad composition

def draw_hud(img: Image.Image, lines: list[str], *, compact: bool = False) -> Image.Image:
    w, h = img.size
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    if compact:
        odraw.rectangle([4, 4, min(w - 4, 178), 22], fill = (10, 14, 24, 165), outline = (66, 86, 118, 180))
        odraw.text((10, 8), lines[0], fill = (224, 236, 252, 255))
    else:
        box_h = 15 * len(lines) + 8
        odraw.rectangle([4, 4, w - 4, 4 + box_h], fill = (10, 14, 24, 178), outline = (72, 102, 145, 200))
        for k, line in enumerate(lines):
            odraw.text((10, 8 + 15 * k), line, fill = (235, 244, 255, 255))
    return Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')

def overlay_hud(
    rgb: np.ndarray,
    hud_lines: list[str] | None = None,
    *,
    compact_title: str | None = None,
) -> np.ndarray:
    if hud_lines:
        return np.asarray(draw_hud(Image.fromarray(rgb, mode = 'RGB'), hud_lines), dtype = np.uint8)
    if compact_title:
        return np.asarray(draw_hud(Image.fromarray(rgb, mode = 'RGB'), [compact_title], compact = True), dtype = np.uint8)
    return rgb

def compose_quad(p00: np.ndarray, p01: np.ndarray, p10: np.ndarray, p11: np.ndarray, divider: bool = True) -> np.ndarray:
    quad = np.concatenate([np.concatenate([p00, p01], axis = 1), np.concatenate([p10, p11], axis = 1)], axis = 0)
    if divider:
        h, w = p00.shape[:2]
        quad[h - 1:h + 1, :, :] = (48, 62, 84)
        quad[:, w - 1:w + 1, :] = (48, 62, 84)
    return quad

def render_quad_from_cameras(
    sim: Any,
    cams: Sequence[CameraSpec],
    hud_lines: list[str] | None = None,
    *,
    divider: bool = True,
) -> np.ndarray:
    panels = sim.render_cameras(cams)
    p00 = overlay_hud(panels[0], hud_lines, compact_title = None if hud_lines else cams[0].name)
    rest = [overlay_hud(panels[i], compact_title = cams[i].name) for i in range(1, 4)]
    return compose_quad(p00, *rest, divider = divider)
