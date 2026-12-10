"""Headless 3D multi-view renderer for CholeSim."""

from __future__ import annotations

import numpy as np
from PIL import ImageDraw

from SRT_H.envs.cholecystectomy.engine import CholeSim, TOOL_CLIP_APPLIER, TOOL_DISSECTOR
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

_L1 = np.array([0.25, -0.78, 0.58]) / np.linalg.norm([0.25, -0.78, 0.58])
_L2 = np.array([-0.55, -0.45, 0.70]) / np.linalg.norm([-0.55, -0.45, 0.70])

_VESSEL_STYLES = {
    0: ((182, 150, 56), (118, 92, 32)),
    1: ((142, 208, 72), (76, 128, 36)),
    2: ((226, 44, 54), (138, 20, 28)),
}


def _shade(base: tuple[int, int, int], normal: np.ndarray, view_dir: np.ndarray, spec_pow: float, spec_gain: float) -> tuple[int, int, int]:
    diff = 0.28 + 0.56 * max(0.0, float(np.dot(normal, _L1))) + 0.20 * max(0.0, float(np.dot(normal, _L2)))
    h = _L1 + view_dir
    hn = np.linalg.norm(h)
    spec = spec_gain * (max(0.0, float(np.dot(normal, h / hn))) ** spec_pow) if hn > 1e-9 else 0.0
    return rgb_tuple((base[0] * diff + 255.0 * spec, base[1] * diff + 255.0 * spec, base[2] * diff + 255.0 * spec))


def default_chole_cameras(sim: CholeSim, width: int = 320, height: int = 240) -> dict[str, CameraSpec]:
    d1 = sim.instrument_state(1)
    dir_r = d1['tip'] - d1['back']
    dn = np.linalg.norm(dir_r)
    dir_r = dir_r / dn if dn > 1e-6 else np.array([-1.0, 0.0, 0.0])

    return {
        'endo_main': CameraSpec([0.004, -0.095, 0.044], [0.004, 0.006, 0.024], fov_deg = 42.0, width = width, height = height, name = 'Laparoscope Main'),
        'calot_closeup': CameraSpec([-0.006, -0.056, 0.030], [-0.007, 0.003, 0.024], fov_deg = 34.0, width = width, height = height, name = "Calot's Triangle Close-Up"),
        'side_profile': CameraSpec([0.105, -0.026, 0.042], [0.010, 0.006, 0.024], fov_deg = 42.0, width = width, height = height, name = 'Lateral Profile (YZ)'),
        'right_wrist': CameraSpec(d1['tip'] - dir_r * 0.028 + np.array([0.0, -0.020, 0.012]), d1['tip'] + dir_r * 0.006, fov_deg = 54.0, width = width, height = height, name = 'Right Tool Wrist Cam'),
    }


def render_chole_camera(sim: CholeSim, cam: CameraSpec, hud_lines: list[str] | None = None) -> np.ndarray:
    img = vignette_backdrop(cam.width, cam.height, (36.0, 22.0, 26.0), scale = 0.65)
    draw = ImageDraw.Draw(img)
    view_dir = cam.eye - cam.target
    view_dir /= max(float(np.linalg.norm(view_dir)), 1e-9)
    items: list[tuple[float, str, tuple]] = []

    # 1. FEM organs (liver=0, gallbladder=1)
    verts, _, tris, t_org = sim.tissue_mesh()
    if len(verts) > 0 and len(tris) > 0:
        u, v, zv, _ = project_points(verts, cam)
        for ti, (i0, i1, i2) in enumerate(tris):
            zc = float(zv[i0] + zv[i1] + zv[i2]) / 3.0
            if zc <= 0.004:
                continue
            p0, p1, p2 = verts[i0], verts[i1], verts[i2]
            n = np.cross(p1 - p0, p2 - p0)
            nn = np.linalg.norm(n)
            if nn < 1e-12:
                continue
            n /= nn
            if np.dot(n, cam.eye - (p0 + p1 + p2) / 3.0) < -0.15:
                continue
            if int(t_org[ti]) == 0:
                col = _shade((138, 46, 52), n, view_dir, 14.0, 0.22)
                out = (max(0, col[0] - 12), max(0, col[1] - 8), max(0, col[2] - 8))
            else:
                col = _shade((66, 152, 98), n, view_dir, 24.0, 0.35)
                out = (max(0, col[0] - 14), max(0, col[1] - 18), max(0, col[2] - 14))
            items.append((zc, 'poly', ([(float(u[i0]), float(v[i0])), (float(u[i1]), float(v[i1])), (float(u[i2]), float(v[i2]))], col, out)))

    # 2. Breakable adhesion fibers
    fibs = sim.fibers()
    if len(fibs['ab']) > 0 and np.any(fibs['intact']):
        ab, kinds = fibs['ab'][fibs['intact']], fibs['kind'][fibs['intact']]
        uf, vf, zf, _ = project_points(ab.reshape(-1, 3), cam)
        for i in range(len(ab)):
            zc = 0.5 * float(zf[2 * i] + zf[2 * i + 1])
            if zc > 0.004:
                k = int(kinds[i])
                col = (232, 198, 206) if k == 0 else (218, 174, 152)
                items.append((zc, 'line', ((float(uf[2 * i]), float(vf[2 * i])), (float(uf[2 * i + 1]), float(vf[2 * i + 1])), col, 2 if k == 0 else 1)))

    # 3. Tubular vessels
    focal = 0.5 * cam.height / np.tan(0.5 * np.deg2rad(cam.fov_deg))
    for vid in (0, 1, 2):
        vs = sim.vessel_state(vid)
        pts = vs['pos']
        if len(pts) < 2:
            continue
        uv_x, uv_y, z_v, _ = project_points(pts, cam)
        c_main, c_dark = _VESSEL_STYLES[vid]
        for i in range(len(pts) - 1):
            if vs['seg_cut'][i]:
                continue
            zc = 0.5 * float(z_v[i] + z_v[i + 1])
            if zc > 0.004:
                pinch = 0.55 if (vs['clipped'][i] or vs['clipped'][i + 1]) else 1.0
                pw = max(2, int(round(2.1 * vs['radius'] * pinch * focal / zc)))
                items.append((zc + 0.0002, 'tube', ((float(uv_x[i]), float(uv_y[i])), (float(uv_x[i + 1]), float(uv_y[i + 1])), c_dark, c_main, pw)))

    # 4. Titanium clips
    cl = sim.clips()
    for i in range(len(cl['pos'])):
        ax = cl['axis'][i]
        ax = ax / max(float(np.linalg.norm(ax)), 1e-9)
        uc, vc, zc_a, _ = project_points(np.vstack([cl['pos'][i] - ax * 0.0028, cl['pos'][i] + ax * 0.0028]), cam)
        zc = 0.5 * float(zc_a[0] + zc_a[1])
        if zc > 0.004:
            col = (255, 110, 90) if int(cl['vessel_id'][i]) == 0 else (232, 242, 255)
            items.append((zc - 0.0005, 'tube', ((float(uc[0]), float(vc[0])), (float(uc[1]), float(vc[1])), (90, 102, 118), col, max(3, int(round(0.0014 * focal / zc))))))

    # 5. Fluid droplets
    dpos, dkind = sim.droplets()
    if len(dpos) > 0:
        ud, vd, zd, _ = project_points(dpos, cam)
        for i in range(len(dpos)):
            if zd[i] > 0.004:
                col = (242, 24, 34) if int(dkind[i]) == 0 else (202, 224, 42)
                items.append((float(zd[i]) - 0.0006, 'dot', (float(ud[i]), float(vd[i]), max(2, int(round(0.0011 * focal / zd[i]))), col)))

    # 6. Bimanual instruments
    right_palettes = {
        TOOL_DISSECTOR: ((242, 178, 48), (224, 208, 178)),
        TOOL_CLIP_APPLIER: ((44, 212, 236), (210, 236, 248)),
    }
    for arm in (0, 1):
        d = sim.instrument_state(arm)
        pos, quat, tip, back, jaw, tmode = d['pos'], d['quat'], d['tip'], d['back'], d['jaw'], d['tool_mode']
        collar = pos - quat_rotate(quat, np.array([0.0, 0.0, 0.014]))
        spread = (0.0008 + 0.0042 * jaw) * quat_rotate(quat, np.array([0.0, 1.0, 0.0]))
        ui, vi, zi, _ = project_points(np.vstack([back, collar, pos, tip + spread, tip - spread]), cam)
        pt = lambda k: (float(ui[k]), float(vi[k]))

        collar_col, jaw_col = ((56, 148, 245), (198, 214, 232)) if arm == 0 else right_palettes.get(tmode, ((238, 68, 138), (236, 238, 246)))
        for a, b, rad, c_dk, c_hi, z_off in (
            (0, 1, 0.0044, (52, 58, 68), (146, 156, 170), 0.0),
            (1, 2, 0.0048, (40, 46, 56), collar_col, 0.0),
            (2, 3, 0.0022, (64, 70, 82), jaw_col, -0.0003),
            (2, 4, 0.0022, (64, 70, 82), jaw_col, -0.0003),
        ):
            zc = 0.5 * float(zi[a] + zi[b])
            if zc > 0.004:
                items.append((zc + z_off, 'tube', (pt(a), pt(b), c_dk, c_hi, max(2, int(round(rad * focal / zc))))))
        if arm == 1 and tmode == TOOL_CLIP_APPLIER and jaw > 0.35 and 0.5 * float(zi[3] + zi[4]) > 0.004:
            items.append((0.5 * float(zi[3] + zi[4]) - 0.0004, 'line', (pt(3), pt(4), (238, 248, 255), 3)))

    rasterize_primitives(draw, items)
    img = draw_hud(img, hud_lines) if hud_lines else draw_hud(img, [cam.name], compact = True)
    return np.asarray(img, dtype = np.uint8)


def render_chole_quad(sim: CholeSim, *, panel_w: int = 320, panel_h: int = 240, hud_lines: list[str] | None = None) -> np.ndarray:
    cams = default_chole_cameras(sim, width = panel_w, height = panel_h)
    return compose_quad(
        render_chole_camera(sim, cams['endo_main'], hud_lines = hud_lines),
        render_chole_camera(sim, cams['calot_closeup']),
        render_chole_camera(sim, cams['side_profile']),
        render_chole_camera(sim, cams['right_wrist']),
    )
