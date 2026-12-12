"""Headless 3D multi-view renderer for SutureSim (backed by native Nim Z-buffer rasterizer)."""

from __future__ import annotations

import numpy as np

from SRT_H.envs.common import CameraSpec, overlay_hud, quat_rotate, render_quad_from_cameras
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


def default_multiview_cameras(sim: SutureSim, width: int = 224, height: int = 224) -> dict[str, CameraSpec]:
    cams = {
        'endo_left': CameraSpec([-0.004, -0.072, 0.056], [0.0, 0.0, 0.010], fov_deg = 40.0, width = width, height = height, name = 'endo_left'),
        'endo_right': CameraSpec([+0.004, -0.072, 0.056], [0.0, 0.0, 0.010], fov_deg = 40.0, width = width, height = height, name = 'endo_right'),
    }
    for arm, key in ((0, 'wrist_left'), (1, 'wrist_right')):
        ds = sim.driver_state(arm)
        cams[key] = CameraSpec(
            ds['pos'] + quat_rotate(ds['quat'], np.array([0.0, 0.008, -0.018])),
            ds['tip'] + quat_rotate(ds['quat'], np.array([0.0, 0.0, 0.012])),
            fov_deg = 55.0, width = width, height = height, name = key,
        )
    return cams


srt_suture_cameras = default_multiview_cameras


def render_multiview_quad(sim: SutureSim, *, panel_w: int = 256, panel_h: int = 224, hud_lines: list[str] | None = None) -> np.ndarray:
    cams = default_multiview_cameras(sim, width = panel_w, height = panel_h)
    side_cam = CameraSpec([0.0, -0.068, 0.022], [0.0, 0.0, 0.010], fov_deg = 38.0, width = panel_w, height = panel_h, name = 'Side Profile (XZ)')
    cam_list = [
        cams['endo_left'],
        side_cam,
        CameraSpec(cams['wrist_left'].eye, cams['wrist_left'].target, fov_deg = cams['wrist_left'].fov_deg, width = panel_w, height = panel_h, name = 'Left Wrist Cam'),
        CameraSpec(cams['wrist_right'].eye, cams['wrist_right'].target, fov_deg = cams['wrist_right'].fov_deg, width = panel_w, height = panel_h, name = 'Right Wrist Cam'),
    ]
    return render_quad_from_cameras(sim, cam_list, hud_lines = hud_lines, divider = False)
