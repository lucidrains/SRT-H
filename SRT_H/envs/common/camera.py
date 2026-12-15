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
