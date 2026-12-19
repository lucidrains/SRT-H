"""Headless 3D multi-view renderer for SutureSim (backed by native Nim Z-buffer rasterizer)."""

from __future__ import annotations

import numpy as np

from SRT_H.envs.common import CameraSpec, EcmRig, overlay_hud, render_quad_from_cameras, wrist_camera
from SRT_H.envs.suturing.engine import SutureSim


def render_camera(
    sim: SutureSim,
    cam: CameraSpec,
    *,
    hud_lines: list[str] | None = None,
    show_anchors: bool = True,
    show_grid: bool = True,
) -> np.ndarray:
    rgb = sim.render_camera(cam, show_anchors = show_anchors, show_grid = show_grid)
    return overlay_hud(rgb, hud_lines)


def default_multiview_cameras(
    sim: SutureSim,
    width: int = 224,
    height: int = 224,
    *,
    wrist_cam_jitters: list[dict] | None = None,
    ecm_rig: EcmRig | None = None,
) -> dict[str, CameraSpec]:
    if ecm_rig is not None:
        endo_left, endo_right = ecm_rig.stereo_cameras(width, height, left_name = 'endo_left', right_name = 'endo_right')
    else:
        endo_left = CameraSpec([-0.004, -0.072, 0.056], [0.0, 0.0, 0.010], fov_deg = 40.0, width = width, height = height, name = 'endo_left')
        endo_right = CameraSpec([+0.004, -0.072, 0.056], [0.0, 0.0, 0.010], fov_deg = 40.0, width = width, height = height, name = 'endo_right')
    cams = {
        'endo_left': endo_left,
        'endo_right': endo_right,
    }
    for arm, key in ((0, 'wrist_left'), (1, 'wrist_right')):
        ds = sim.driver_state(arm)
        j = wrist_cam_jitters[arm] if wrist_cam_jitters is not None else None
        cams[key] = wrist_camera(
            ds, width = width, height = height, name = key,
            fov_deg = 58.0, back_dist = 0.028, radial_up = 0.0135, look_ahead = 0.014,
            calib_jitter = j,
        )
    return cams


srt_suture_cameras = default_multiview_cameras


def render_multiview_quad(
    sim: SutureSim,
    *,
    panel_w: int = 256,
    panel_h: int = 224,
    hud_lines: list[str] | None = None,
    rig: str = 'diagnostic',
    wrist_cam_jitters: list[dict] | None = None,
    ecm_rig: EcmRig | None = None,
) -> np.ndarray:
    cams = default_multiview_cameras(sim, width = panel_w, height = panel_h, wrist_cam_jitters = wrist_cam_jitters, ecm_rig = ecm_rig)
    wl, wr = cams['wrist_left'], cams['wrist_right']
    wl_cam = CameraSpec(wl.eye, wl.target, up = wl.up, fov_deg = wl.fov_deg, width = panel_w, height = panel_h, name = 'Left Wrist Cam')
    wr_cam = CameraSpec(wr.eye, wr.target, up = wr.up, fov_deg = wr.fov_deg, width = panel_w, height = panel_h, name = 'Right Wrist Cam')
    if rig == 'srt':
        el = CameraSpec(cams['endo_left'].eye, cams['endo_left'].target, up = cams['endo_left'].up, fov_deg = cams['endo_left'].fov_deg, width = panel_w, height = panel_h, name = 'Endoscope Left')
        er = CameraSpec(cams['endo_right'].eye, cams['endo_right'].target, up = cams['endo_right'].up, fov_deg = cams['endo_right'].fov_deg, width = panel_w, height = panel_h, name = 'Endoscope Right')
        cam_list = [el, er, wl_cam, wr_cam]
    else:
        side_cam = CameraSpec([0.0, -0.068, 0.022], [0.0, 0.0, 0.010], fov_deg = 38.0, width = panel_w, height = panel_h, name = 'Side Profile (XZ)')
        cam_list = [cams['endo_left'], side_cam, wl_cam, wr_cam]
    return render_quad_from_cameras(sim, cam_list, hud_lines = hud_lines, divider = False)
