"""Headless 3D multi-view renderer for HerniaSim (backed by native Nim Z-buffer rasterizer)."""

from __future__ import annotations

import numpy as np

from SRT_H.envs.common import CameraSpec, EcmRig, overlay_hud, render_quad_from_cameras, wrist_camera
from SRT_H.envs.inguinal_hernia.engine import HerniaSim


def default_hernia_cameras(
    sim: HerniaSim,
    width: int = 320,
    height: int = 240,
    *,
    wrist_cam_jitters: list[dict] | None = None,
    ecm_rig: EcmRig | None = None,
) -> dict[str, CameraSpec]:
    d1 = sim.instrument_state(1)
    j1 = wrist_cam_jitters[1] if wrist_cam_jitters is not None else None
    endo_main = (
        ecm_rig.mono_camera(width, height, name = 'Laparoscope Main (TAPP)')
        if ecm_rig is not None and ecm_rig.cfg.enabled
        else CameraSpec([0.002, -0.108, 0.039], [0.002, 0.014, 0.028], fov_deg = 47.0, width = width, height = height, name = 'Laparoscope Main (TAPP)')
    )
    return {
        'endo_main': endo_main,
        'mpo_closeup': CameraSpec([0.002, -0.068, 0.031], [0.002, 0.014, 0.025], fov_deg = 34.0, width = width, height = height, name = 'Myopectineal Orifice Close-Up'),
        'side_profile': CameraSpec([-0.102, -0.044, 0.040], [0.004, 0.012, 0.028], fov_deg = 44.0, width = width, height = height, name = 'Medial Oblique Profile'),
        'right_wrist': wrist_camera(d1, width = width, height = height, name = 'Right Tool Wrist Cam', fov_deg = 54.0, back_dist = 0.026, offset = (0.0, -0.018, 0.012), calib_jitter = j1),
    }


def srt_hernia_cameras(
    sim: HerniaSim,
    width: int = 128,
    height: int = 128,
    *,
    endo_left_pos: tuple[float, float, float] = (-0.003, -0.102, 0.039),
    endo_right_pos: tuple[float, float, float] = (0.007, -0.102, 0.039),
    endo_target: tuple[float, float, float] = (0.002, 0.014, 0.028),
    endo_fov_deg: float = 47.0,
    wrist_fov_deg: float = 56.0,
    wrist_back_dist: float = 0.026,
    wrist_offset: tuple[float, float, float] = (0.0, -0.016, 0.011),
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
        endo_left = CameraSpec(list(endo_left_pos), list(endo_target), fov_deg = endo_fov_deg, width = width, height = height, name = 'Endoscope Left')
        endo_right = CameraSpec(list(endo_right_pos), list(endo_target), fov_deg = endo_fov_deg, width = width, height = height, name = 'Endoscope Right')
    return {
        'endo_left': endo_left,
        'endo_right': endo_right,
        'wrist_left': wrist_camera(d0, width = width, height = height, name = 'Left Wrist Cam', fov_deg = wrist_fov_deg, back_dist = wrist_back_dist, offset = wrist_offset, calib_jitter = j0),
        'wrist_right': wrist_camera(d1, width = width, height = height, name = 'Right Wrist Cam', fov_deg = wrist_fov_deg, back_dist = wrist_back_dist, offset = wrist_offset, calib_jitter = j1),
    }


def render_hernia_camera(
    sim: HerniaSim,
    cam: CameraSpec,
    hud_lines: list[str] | None = None,
    *,
    show_hud: bool = True,
) -> np.ndarray:
    rgb = sim.render_camera(cam)
    if not show_hud:
        return rgb
    return overlay_hud(rgb, hud_lines, compact_title = None if hud_lines else cam.name)


def render_hernia_quad(
    sim: HerniaSim,
    *,
    panel_w: int = 320,
    panel_h: int = 240,
    hud_lines: list[str] | None = None,
    rig: str = 'diagnostic',
    wrist_cam_jitters: list[dict] | None = None,
    ecm_rig: EcmRig | None = None,
) -> np.ndarray:
    cams = (
        srt_hernia_cameras(sim, width = panel_w, height = panel_h, wrist_cam_jitters = wrist_cam_jitters, ecm_rig = ecm_rig)
        if rig == 'srt'
        else default_hernia_cameras(sim, width = panel_w, height = panel_h, wrist_cam_jitters = wrist_cam_jitters, ecm_rig = ecm_rig)
    )
    keys = ('endo_left', 'endo_right', 'wrist_left', 'wrist_right') if rig == 'srt' else ('endo_main', 'mpo_closeup', 'side_profile', 'right_wrist')
    return render_quad_from_cameras(sim, [cams[k] for k in keys], hud_lines = hud_lines)
