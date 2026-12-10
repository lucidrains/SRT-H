"""Headless 3D multi-view renderer for SutureSim."""

from __future__ import annotations

import numpy as np
from PIL import ImageDraw

from SRT_H.envs.common import (
    CameraSpec,
    compose_quad,
    draw_hud,
    project_points,
    quat_rotate,
    rasterize_primitives,
    rgb_tuple,
    vignette_backdrop,
)
from SRT_H.envs.suturing.engine import SutureSim

_LIGHT = np.array([0.35, -0.45, 0.82]) / np.linalg.norm([0.35, -0.45, 0.82])


def render_camera(
    sim: SutureSim,
    cam: CameraSpec,
    *,
    hud_lines: list[str] | None = None,
    show_anchors: bool = True,
    show_grid: bool = True,
) -> np.ndarray:
    img = vignette_backdrop(cam.width, cam.height, (18.0, 22.0, 30.0), scale = 0.55)
    draw = ImageDraw.Draw(img, 'RGBA')
    items: list[tuple[float, str, tuple]] = []

    # 1. Floor grid
    if show_grid:
        fz = sim.config.floor_z
        vals = np.linspace(-0.04, 0.04, 9)
        gpts = np.array([[x, y, fz] for v in vals for x, y in ((v, -0.04), (v, 0.04), (-0.04, v), (0.04, v))], dtype = np.float64)
        gu, gv, gz, _ = project_points(gpts, cam)
        for k in range(0, len(gpts), 2):
            if gz[k] > 0.005 and gz[k + 1] > 0.005:
                draw.line([(gu[k], gv[k]), (gu[k + 1], gv[k + 1])], fill = (45, 52, 66, 160), width = 1)

    # 2. Deformable FEM tissue lips
    verts, tris, lips = sim.tissue_mesh()
    if len(verts) > 0 and len(tris) > 0:
        tu, tv, tz, _ = project_points(verts, cam)
        v0, v1, v2 = verts[tris[:, 0]], verts[tris[:, 1]], verts[tris[:, 2]]
        normals = np.cross(v1 - v0, v2 - v0)
        normals /= np.maximum(np.linalg.norm(normals, axis = -1, keepdims = True), 1e-12)
        centroids = (v0 + v1 + v2) / 3.0
        views = cam.eye[None, :] - centroids
        views /= np.maximum(np.linalg.norm(views, axis = -1, keepdims = True), 1e-12)
        facing = np.sum(normals * views, axis = -1)
        diff = np.clip(np.sum(normals * _LIGHT[None, :], axis = -1), 0.0, 1.0)
        half = _LIGHT[None, :] + views
        half /= np.maximum(np.linalg.norm(half, axis = -1, keepdims = True), 1e-12)
        spec = np.clip(np.sum(normals * half, axis = -1), 0.0, 1.0) ** 18
        tri_z = (tz[tris[:, 0]] + tz[tris[:, 1]] + tz[tris[:, 2]]) / 3.0
        inner_wound = np.abs(centroids[:, 0]) < 0.0045

        for ti, (i0, i1, i2) in enumerate(tris):
            if facing[ti] < -0.05 or tri_z[ti] < 0.005:
                continue
            base = np.array([185.0, 62.0, 68.0]) if inner_wound[ti] else (np.array([224.0, 138.0, 128.0]) if lips[i0] == 0 else np.array([218.0, 130.0, 124.0]))
            col = base * (0.32 + 0.68 * diff[ti]) + np.array([255.0, 235.0, 230.0]) * (0.28 * spec[ti])
            items.append((float(tri_z[ti]), 'poly', ([(tu[i0], tv[i0]), (tu[i1], tv[i1]), (tu[i2], tv[i2])], rgb_tuple(col), rgb_tuple(col * 0.84))))

    # 3. Piercing anchors
    if show_anchors:
        anc = sim.anchors()
        active = anc[anc[:, 6] > 0.5] if len(anc) > 0 else np.empty((0, 7))
        if len(active) > 0:
            au, av, az, af = project_points(active[:, :3], cam)
            for k in range(len(active)):
                if az[k] > 0.005:
                    ts = float(np.clip(active[k, 4] / max(sim.config.tissue_tear_force, 0.5), 0.0, 1.0))
                    col = (255, int(220 * (1 - ts) + 40 * ts), int(60 * (1 - ts)), 235)
                    items.append((float(az[k]) - 0.0005, 'dot', (au[k], av[k], max(2.5, min(6.0, af * 0.0009 / max(az[k], 1e-3))), col, (255, 255, 255, 220))))

    # 4. Curved needle
    arc = sim.needle_arc_points(20)
    if np.linalg.norm(arc[-1] - arc[0]) > 1e-5:
        nu, nv, nz, nf = project_points(arc, cam)
        for k in range(len(arc) - 1):
            zm = 0.5 * (nz[k] + nz[k + 1])
            if zm > 0.005:
                col = (235, 245, 255) if k < 3 else (195, 205, 218)
                items.append((float(zm) - 0.0003, 'seg', ((nu[k], nv[k]), (nu[k + 1], nv[k + 1]), max(2, int(round(nf * 0.00055 / max(zm, 1e-3)))), col, (255, 255, 255))))

    # 5. Cosserat suture thread
    spts = sim.suture_positions()
    if len(spts) >= 2:
        su, sv, sz, sf = project_points(spts, cam)
        n_seg = len(spts) - 1
        for k in range(n_seg):
            zm = 0.5 * (sz[k] + sz[k + 1])
            if zm <= 0.005:
                continue
            frac = k / max(1, n_seg - 1)
            if frac < 0.72:
                uc = frac / 0.72
                col = (int(45 + 65 * uc), int(215 - 95 * uc), int(255 - 20 * uc))
            else:
                uc = (frac - 0.72) / 0.28
                col = (int(110 + 140 * uc), int(120 + 75 * uc), int(235 - 185 * uc))
            hi = tuple(min(255, c + 65) for c in col)
            items.append((float(zm), 'seg', ((su[k], sv[k]), (su[k + 1], sv[k + 1]), max(2, int(round(sf * sim.config.suture_radius * 2.1 / max(zm, 1e-3)))), col, hi)))

    # 6. Bimanual wristed needle drivers
    tel = sim.telemetry()
    for arm in (0, 1):
        ds = sim.driver_state(arm)
        p_w, q_w, tip_w = ds['pos'], ds['quat'], ds['tip']
        if np.linalg.norm(tip_w - p_w) < 1e-6:
            continue
        shaft = np.linspace(p_w + quat_rotate(q_w, np.array([0.0, 0.0, -0.055])), p_w, 7)
        shu, shv, shz, shf = project_points(shaft, cam)
        tint = (80, 175, 255) if arm == 0 else (255, 130, 95)
        for k in range(len(shaft) - 1):
            zm = 0.5 * (shz[k] + shz[k + 1])
            if zm > 0.005:
                items.append((float(zm), 'seg', ((shu[k], shv[k]), (shu[k + 1], shv[k + 1]), max(3, int(round(shf * 0.0022 * 1.8 / max(zm, 1e-3)))), (105, 112, 125) if k < 4 else tint, (210, 220, 232))))

        grasp = tel['left_grasp_type'] if arm == 0 else tel['right_grasp_type']
        side = quat_rotate(q_w, np.array([0.0007 if grasp > 0 else 0.0022, 0.0, 0.0]))
        ju, jv, jz, jf = project_points(np.array([p_w, tip_w + side, tip_w - side]), cam)
        for ji in (1, 2):
            zm = 0.5 * (jz[0] + jz[ji])
            if zm > 0.005:
                items.append((float(zm), 'seg', ((ju[0], jv[0]), (ju[ji], jv[ji]), max(2, int(round(jf * 0.0014 / max(zm, 1e-3)))), (110, 245, 165) if grasp > 0 else (185, 195, 208), (245, 250, 255))))

    rasterize_primitives(draw, items)
    if hud_lines:
        img = draw_hud(img, hud_lines)
    return np.asarray(img, dtype = np.uint8)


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


def render_multiview_quad(sim: SutureSim, *, panel_w: int = 256, panel_h: int = 224, hud_lines: list[str] | None = None) -> np.ndarray:
    cams = default_multiview_cameras(sim, width = panel_w, height = panel_h)
    side_cam = CameraSpec([0.0, -0.068, 0.022], [0.0, 0.0, 0.010], fov_deg = 38.0, width = panel_w, height = panel_h, name = 'side_profile')
    return compose_quad(
        render_camera(sim, cams['endo_left'], hud_lines = hud_lines),
        render_camera(sim, side_cam, hud_lines = ['Side Profile (XZ)']),
        render_camera(sim, cams['wrist_left'], hud_lines = ['Left Wrist Cam']),
        render_camera(sim, cams['wrist_right'], hud_lines = ['Right Wrist Cam']),
        divider = False,
    )
