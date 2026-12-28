"""Headless 3D multi-view renderer for CholeSim (backed by native Nim Z-buffer rasterizer)."""

from __future__ import annotations

import numpy as np

from SRT_H.envs.cholecystectomy.engine import CholeSim
from SRT_H.envs.common import CameraSpec, EcmRig, overlay_hud, render_quad_from_cameras, wrist_camera


def default_chole_cameras(
    sim: CholeSim,
    width: int = 320,
    height: int = 240,
    *,
    wrist_cam_jitters: list[dict] | None = None,
    ecm_rig: EcmRig | None = None,
) -> dict[str, CameraSpec]:
    d1 = sim.instrument_state(1)
    j1 = wrist_cam_jitters[1] if wrist_cam_jitters is not None else None
    endo_main = (
        ecm_rig.mono_camera(width, height, name = 'Laparoscope Main')
        if ecm_rig is not None and ecm_rig.cfg.enabled
        else CameraSpec([0.004, -0.095, 0.044], [0.004, 0.006, 0.024], fov_deg = 42.0, width = width, height = height, name = 'Laparoscope Main')
    )
    return {
        'endo_main': endo_main,
        'calot_closeup': CameraSpec([-0.006, -0.056, 0.030], [-0.007, 0.003, 0.024], fov_deg = 34.0, width = width, height = height, name = "Calot's Triangle Close-Up"),
        'side_profile': CameraSpec([0.105, -0.026, 0.042], [0.010, 0.006, 0.024], fov_deg = 42.0, width = width, height = height, name = 'Lateral Profile (YZ)'),
        'right_wrist': wrist_camera(d1, width = width, height = height, name = 'Right Tool Wrist Cam', fov_deg = 54.0, back_dist = 0.028, offset = (0.0, -0.020, 0.012), calib_jitter = j1),
    }


def srt_chole_cameras(
    sim: CholeSim,
    width: int = 128,
    height: int = 128,
    *,
    wrist_cam_jitters: list[dict] | None = None,
    ecm_rig: EcmRig | None = None,
    d0: dict | None = None,
    d1: dict | None = None,
) -> dict[str, CameraSpec]:
    """Canonical 4-camera SRT-H rig: stereo laparoscope + cannula-mounted left/right wrist cameras."""
    d0 = sim.instrument_state(0) if d0 is None else d0
    d1 = sim.instrument_state(1) if d1 is None else d1
    j0 = wrist_cam_jitters[0] if wrist_cam_jitters is not None else None
    j1 = wrist_cam_jitters[1] if wrist_cam_jitters is not None else None
    if ecm_rig is not None:
        endo_left, endo_right = ecm_rig.stereo_cameras(width, height, left_name = 'Endoscope Left', right_name = 'Endoscope Right')
    else:
        endo_left = CameraSpec([-0.001, -0.094, 0.044], [0.004, 0.006, 0.024], fov_deg = 44.0, width = width, height = height, name = 'Endoscope Left')
        endo_right = CameraSpec([+0.009, -0.094, 0.044], [0.004, 0.006, 0.024], fov_deg = 44.0, width = width, height = height, name = 'Endoscope Right')
    return {
        'endo_left': endo_left,
        'endo_right': endo_right,
        'wrist_left': wrist_camera(d0, width = width, height = height, name = 'Left Wrist Cam', fov_deg = 56.0, back_dist = 0.026, offset = (0.0, -0.016, 0.011), calib_jitter = j0),
        'wrist_right': wrist_camera(d1, width = width, height = height, name = 'Right Wrist Cam', fov_deg = 56.0, back_dist = 0.026, offset = (0.0, -0.016, 0.011), calib_jitter = j1),
    }


def render_chole_camera(
    sim: CholeSim,
    cam: CameraSpec,
    hud_lines: list[str] | None = None,
    *,
    show_hud: bool = True,
) -> np.ndarray:
    rgb = sim.render_camera(cam)
    if not show_hud:
        return rgb
    return overlay_hud(rgb, hud_lines, compact_title = None if hud_lines else cam.name)


def render_chole_quad(
    sim: CholeSim,
    *,
    panel_w: int = 320,
    panel_h: int = 240,
    hud_lines: list[str] | None = None,
    rig: str = 'diagnostic',
    wrist_cam_jitters: list[dict] | None = None,
    ecm_rig: EcmRig | None = None,
) -> np.ndarray:
    cams = (
        srt_chole_cameras(sim, width = panel_w, height = panel_h, wrist_cam_jitters = wrist_cam_jitters, ecm_rig = ecm_rig)
        if rig == 'srt'
        else default_chole_cameras(sim, width = panel_w, height = panel_h, wrist_cam_jitters = wrist_cam_jitters, ecm_rig = ecm_rig)
    )
    keys = ('endo_left', 'endo_right', 'wrist_left', 'wrist_right') if rig == 'srt' else ('endo_main', 'calot_closeup', 'side_profile', 'right_wrist')
    return render_quad_from_cameras(sim, [cams[k] for k in keys], hud_lines = hud_lines)
