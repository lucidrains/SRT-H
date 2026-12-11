from __future__ import annotations

import numpy as np
from PIL import ImageDraw

from SRT_H.envs.appendectomy.engine import AppendSim, TOOL_CAUTERY, TOOL_DISSECTOR, TOOL_ENDOLOOP
from SRT_H.envs.common import (
    CameraSpec,
    add_instrument_primitives,
    compose_quad,
    draw_hud,
    lerp_rgb,
    ortho_basis,
    project_points,
    quat_rotate,
    rasterize_primitives,
    shade_lambert,
    vignette_backdrop,
)

# helpers

def _ring_points(center: np.ndarray, u: np.ndarray, v: np.ndarray, radius: float, n: int = 16) -> np.ndarray:
    ang = np.linspace(0.0, 2.0 * np.pi, n + 1)
    return center[None, :] + radius * (np.cos(ang)[:, None] * u[None, :] + np.sin(ang)[:, None] * v[None, :])

# cameras

def default_append_cameras(sim: AppendSim, width: int = 320, height: int = 240) -> dict[str, CameraSpec]:
    d1 = sim.instrument_state(1)
    dir_r = d1['tip'] - d1['back']
    dn = np.linalg.norm(dir_r)
    dir_r = dir_r / dn if dn > 1e-6 else np.array([-1.0, 0.0, 0.0])

    return {
        'endo_main': CameraSpec([0.008, -0.120, 0.054], [0.008, 0.006, 0.038], fov_deg = 46.0, width = width, height = height, name = 'Laparoscope Main'),
        'meso_closeup': CameraSpec([-0.002, -0.068, 0.032], [-0.002, 0.003, 0.024], fov_deg = 29.0, width = width, height = height, name = 'Mesoappendix & Base Close-Up'),
        'side_profile': CameraSpec([0.118, -0.026, 0.048], [0.012, 0.006, 0.036], fov_deg = 45.0, width = width, height = height, name = 'Lateral Profile (YZ)'),
        'right_wrist': CameraSpec(d1['tip'] - dir_r * 0.028 + np.array([0.0, -0.020, 0.012]), d1['tip'] + dir_r * 0.006, fov_deg = 54.0, width = width, height = height, name = 'Right Tool Wrist Cam'),
    }

# renderer

def render_append_camera(sim: AppendSim, cam: CameraSpec, hud_lines: list[str] | None = None) -> np.ndarray:
    img = vignette_backdrop(cam.width, cam.height, (38.0, 22.0, 26.0), scale = 0.65)
    draw = ImageDraw.Draw(img)
    view_dir = cam.eye - cam.target
    view_dir /= max(float(np.linalg.norm(view_dir)), 1e-9)
    focal = 0.5 * cam.height / np.tan(0.5 * np.deg2rad(cam.fov_deg))
    items: list[tuple[float, str, tuple]] = []
    tel = sim.telemetry()

    # deformable organs (cecum = 0, appendix = 1, mesoappendix bed = 2)

    organ_styles = {
        0: ((162, 84, 88) if tel['cecum_injured'] else (194, 122, 130), 16.0, 0.25, (14, 10, 10)),
        1: ((220, 74, 80), 26.0, 0.38, (18, 12, 12)),
        2: ((184, 152, 96), 10.0, 0.14, (12, 10, 8)),
    }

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
            base, sp, sg, edge = organ_styles[int(t_org[ti])]
            col = shade_lambert(base, n, view_dir, sp, sg)
            out = (max(0, col[0] - edge[0]), max(0, col[1] - edge[1]), max(0, col[2] - edge[2]))
            items.append((zc, 'poly', ([(float(u[i0]), float(v[i0])), (float(u[i1]), float(v[i1])), (float(u[i2]), float(v[i2]))], col, out)))

    # connective fibers

    fibs = sim.fibers()
    if len(fibs['ab']) > 0 and np.any(fibs['intact']):
        ab, kinds = fibs['ab'][fibs['intact']], fibs['kind'][fibs['intact']]
        uf, vf, zf, _ = project_points(ab.reshape(-1, 3), cam)
        for i in range(len(ab)):
            zc = 0.5 * float(zf[2 * i] + zf[2 * i + 1])
            if zc > 0.004:
                is_win = int(kinds[i]) == 0
                col = (240, 208, 214) if is_win else (228, 202, 148)
                items.append((zc, 'line', ((float(uf[2 * i]), float(vf[2 * i])), (float(uf[2 * i + 1]), float(vf[2 * i + 1])), col, 2 if is_win else 1)))

    # vessels

    vessel_colors = {0: ((196, 36, 48), (116, 16, 24)), 1: ((224, 134, 126), (144, 72, 68))}
    for vid in (0, 1, 2):
        vs = sim.vessel_state(vid)
        pts = vs['pos']
        if len(pts) < 2:
            continue
        ux, uy, zv, _ = project_points(pts, cam)
        for i in range(len(pts) - 1):
            if vs['seg_cut'][i]:
                continue
            zc = 0.5 * float(zv[i] + zv[i + 1])
            if zc <= 0.004:
                continue
            if vid in vessel_colors:
                c_main, c_dark = vessel_colors[vid]
            else:
                cg = 0.5 * (vs['coag'][i] + vs['coag'][i + 1])
                tp = 0.5 * (vs['temp'][i] + vs['temp'][i + 1])
                c_main = lerp_rgb((236, 46, 56), (206, 184, 142), cg)
                c_dark = lerp_rgb((142, 20, 28), (118, 98, 72), cg)
                if tp > 65.0:
                    c_main = lerp_rgb(c_main, (255, 214, 108), 0.55 * min(1.0, (tp - 65.0) / 35.0))
            pinch = 0.50 if (vs['looped'][i] or vs['looped'][i + 1]) else (0.72 if (vid == 2 and (vs['coag'][i] > 0.8 or vs['coag'][i + 1] > 0.8)) else 1.0)
            pw = max(2, int(round(2.1 * vs['radius'] * pinch * focal / zc)))
            items.append((zc + 0.0002, 'tube', ((float(ux[i]), float(uy[i])), (float(ux[i + 1]), float(uy[i + 1])), c_dark, c_main, pw)))

    # suture loops

    lps = sim.loops()
    for i in range(len(lps['pos'])):
        vid, nidx = int(lps['vessel_id'][i]), int(lps['node_idx'][i])
        vpts = sim.vessel_state(vid)['pos']
        _, u_b, v_b = ortho_basis(vpts[min(len(vpts) - 1, nidx + 1)] - vpts[max(0, nidx - 1)])
        ring = _ring_points(lps['pos'][i], u_b, v_b, 0.0052 * (1.0 - 0.52 * float(lps['tightness'][i])), n = 12)
        tail = np.vstack([ring[0], ring[0] + u_b * 0.0045 + np.array([0.0, -0.002, -0.002])])
        ur, vr, zr, _ = project_points(ring, cam)
        ut, vt, zt, _ = project_points(tail, cam)
        c_hi, c_dk = ((255, 110, 90), (145, 42, 36)) if vid == 0 else ((206, 152, 255), (106, 54, 178))
        for k in range(len(ring) - 1):
            zc = 0.5 * float(zr[k] + zr[k + 1])
            if zc > 0.004:
                items.append((zc - 0.0005, 'tube', ((float(ur[k]), float(vr[k])), (float(ur[k + 1]), float(vr[k + 1])), c_dk, c_hi, max(2, int(round(0.00095 * focal / zc))))))
        if 0.5 * float(zt[0] + zt[1]) > 0.004:
            items.append((0.5 * float(zt[0] + zt[1]) - 0.0006, 'line', ((float(ut[0]), float(vt[0])), (float(ut[1]), float(vt[1])), c_hi, 2)))

    # retrieval pouch

    bag = sim.endobag_state()
    ax_b, u_b, v_b = ortho_basis(bag['axis'])
    m_pos, depth = bag['mouth_pos'], bag['depth']
    r_mouth = bag['open_radius'] * (1.0 - 0.78 * bag['closure'])
    r_body = bag['open_radius'] * 1.04
    rim_pts = _ring_points(m_pos, u_b, v_b, r_mouth)
    mid_pts = _ring_points(m_pos + ax_b * (0.55 * depth), u_b, v_b, r_body)
    bot_pts = _ring_points(m_pos + ax_b * depth, u_b, v_b, 0.48 * r_body)

    rim_col = (88, 244, 184) if bag['closed'] else ((124, 224, 255) if bag['appendix_in_bag'] else (164, 206, 232))
    rib_col = (78, 212, 168) if bag['closed'] else (72, 168, 204)

    u_rm, v_rm, z_rm, _ = project_points(rim_pts, cam)
    u_md, v_md, z_md, _ = project_points(mid_pts, cam)
    u_bt, v_bt, z_bt, _ = project_points(bot_pts, cam)
    for k in range(16):
        if 0.5 * float(z_rm[k] + z_rm[k + 1]) > 0.004:
            zc = 0.5 * float(z_rm[k] + z_rm[k + 1])
            items.append((zc - 0.0004, 'tube', ((float(u_rm[k]), float(v_rm[k])), (float(u_rm[k + 1]), float(v_rm[k + 1])), (42, 74, 96), rim_col, max(2, int(round(0.0011 * focal / zc))))))
        for ua, va, za in ((u_md, v_md, z_md), (u_bt, v_bt, z_bt)):
            if 0.5 * float(za[k] + za[k + 1]) > 0.004:
                items.append((0.5 * float(za[k] + za[k + 1]) + 0.0006, 'line', ((float(ua[k]), float(va[k])), (float(ua[k + 1]), float(va[k + 1])), rib_col, 1)))
        if k % 2 == 0:
            for (u0, v0, z0), (u1, v1, z1) in (((u_rm, v_rm, z_rm), (u_md, v_md, z_md)), ((u_md, v_md, z_md), (u_bt, v_bt, z_bt))):
                if 0.5 * float(z0[k] + z1[k]) > 0.004:
                    items.append((0.5 * float(z0[k] + z1[k]) + 0.0005, 'line', ((float(u0[k]), float(v0[k])), (float(u1[k]), float(v1[k])), rib_col, 1)))

    utb, vtb, ztb, _ = project_points(np.vstack([m_pos, bag['tab_pos']]), cam)
    if ztb[1] > 0.004:
        items.append((0.5 * float(ztb[0] + ztb[1]) - 0.0005, 'line', ((float(utb[0]), float(vtb[0])), (float(utb[1]), float(vtb[1])), (86, 236, 174), 2)))
        items.append((float(ztb[1]) - 0.0007, 'dot', (float(utb[1]), float(vtb[1]), max(3, int(round(0.0022 * focal / ztb[1]))), (72, 240, 172), (24, 96, 68))))

    # droplets & cautery smoke

    droplet_styles = {0: ((242, 24, 34), 0.0011), 1: ((186, 166, 44), 0.0011), 2: ((212, 220, 230), 0.0016)}
    dpos, dkind = sim.droplets()
    if len(dpos) > 0:
        ud, vd, zd, _ = project_points(dpos, cam)
        for i in range(len(dpos)):
            if zd[i] > 0.004:
                col, rad_m = droplet_styles[int(dkind[i])]
                items.append((float(zd[i]) - 0.0006, 'dot', (float(ud[i]), float(vd[i]), max(2, int(round(rad_m * focal / zd[i]))), col)))

    # instruments

    right_palettes = {
        TOOL_DISSECTOR: ((242, 178, 48), (224, 208, 178)),
        TOOL_CAUTERY: ((255, 134, 28), (242, 214, 140)),
        TOOL_ENDOLOOP: ((178, 108, 252), (218, 198, 246)),
    }
    for arm in (0, 1):
        d = sim.instrument_state(arm)
        js = sim.jaw_state(arm)
        tmode = d['tool_mode']
        collar_col, jaw_col = ((56, 148, 245), (198, 214, 232)) if arm == 0 else right_palettes.get(tmode, ((238, 68, 138), (236, 238, 246)))
        if arm == 1 and tmode == TOOL_CAUTERY and d['cautery_active']:
            jaw_col = (255, 226, 92)
        add_instrument_primitives(items, d, cam, focal, collar_col, jaw_col, quat_rotate, jaw_state = js)

        if arm == 1 and tmode == TOOL_CAUTERY and d['cautery_active']:
            ut, vt, zt, _ = project_points(d['tip'][None, :], cam)
            if zt[0] > 0.004:
                items.append((float(zt[0]) - 0.0008, 'dot', (float(ut[0]), float(vt[0]), max(4, int(round(0.0028 * focal / zt[0]))), (255, 216, 76), (255, 118, 24))))

        if arm == 1 and tmode == TOOL_ENDOLOOP and d['jaw'] > 0.35:
            z_dir = quat_rotate(d['quat'], np.array([0.0, 0.0, 1.0]))
            y_dir = quat_rotate(d['quat'], np.array([0.0, 1.0, 0.0]))
            lasso = _ring_points(d['tip'] + z_dir * 0.0038, z_dir, y_dir, 0.0046, n = 12)
            ul, vl, zl, _ = project_points(lasso, cam)
            for k in range(len(lasso) - 1):
                zc = 0.5 * float(zl[k] + zl[k + 1])
                if zc > 0.004:
                    items.append((zc - 0.0005, 'line', ((float(ul[k]), float(vl[k])), (float(ul[k + 1]), float(vl[k + 1])), (214, 158, 255), 2)))

    rasterize_primitives(draw, items)
    img = draw_hud(img, hud_lines) if hud_lines else draw_hud(img, [cam.name], compact = True)
    return np.asarray(img, dtype = np.uint8)


def render_append_quad(sim: AppendSim, *, panel_w: int = 320, panel_h: int = 240, hud_lines: list[str] | None = None) -> np.ndarray:
    cams = default_append_cameras(sim, width = panel_w, height = panel_h)
    return compose_quad(
        render_append_camera(sim, cams['endo_main'], hud_lines = hud_lines),
        render_append_camera(sim, cams['meso_closeup']),
        render_append_camera(sim, cams['side_profile']),
        render_append_camera(sim, cams['right_wrist']),
    )
