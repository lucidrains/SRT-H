from __future__ import annotations

from pathlib import Path

import imageio.v2 as imageio
import mlx.core as mx
import mujoco
import numpy as np
from PIL import Image, ImageDraw
import torch
from mujoco_warp.mps.nedo import FlexNeDOEngine, GeomPrimitive, NeDOConfig

from suture_warp.assets import (
    HOLE_COL_HALF,
    HOLE_L_POS,
    HOLE_R_POS,
    LIP_HX,
    LIP_HY,
    LIP_HZ,
    LIP_L_POS,
    LIP_R_POS,
    SKIN_TOP,
    SKIN_VIS_NAMES,
    build_mj_assets,
    build_suture_xml,
    compute_normals,
    exists,
)
from suture_warp.env import BimanualSutureEnv, apply_bimanual_delta, sample_reset_state

# firm 3d Neo-Hookean porcine dermis FEM (`FlexNeDOEngine`) with per-world wound offset support

class DeformablePigskinNeDO:
    """Firm porcine-dermis 3D Neo-Hookean FEM (`FlexNeDOEngine`, E = 260 kPa) with subtle elastic rim response."""

    def __init__(self, mjm_vis: mujoco.MjModel, nx: int = 9, ny: int = 15, nz: int = 3):
        self.mjm_vis = mjm_vis
        self.nx, self.ny, self.nz = nx, ny, nz
        self.engines: dict[str, FlexNeDOEngine] = {}
        self.rest_tet: dict[str, np.ndarray] = {}
        self.lip_info: dict[str, dict] = {}
        self.hole_weights: dict[str, mx.array] = {}

        cfg = NeDOConfig(
            dt = 0.005,
            iterations = 14,
            young_modulus = 260_000.,
            poisson_ratio = 0.45,
            density = 1050.,
            damping_rate = 26.,
            contact_stiffness = 2.6e5,
            contact_radius = 0.0004,
            friction = 0.35,
            truncate = True,
            truncation_margin = 0.0002,
        )

        p_far = np.array([0., 0., 0.50], dtype = np.float32)
        m_id = np.eye(3, dtype = np.float32)

        for name, pos_w, hole_p, side in (
            ('lip_left', LIP_L_POS, HOLE_L_POS, -1),
            ('lip_right', LIP_R_POS, HOLE_R_POS, +1),
        ):
            verts, tets, pinned, lo, hi = self._build_lip_tets(pos_w, nx, ny, nz, outer_side = side)
            geom_l = GeomPrimitive(
                geom_id = 0,
                geom_type = int(mujoco.mjtGeom.mjGEOM_SPHERE),
                pos = p_far.copy(),
                mat = m_id.copy(),
                size = np.array([0.0020, 0., 0.], dtype = np.float32),
                prev_pos = p_far.copy(),
                prev_mat = m_id.copy(),
            )

            self.engines[name] = FlexNeDOEngine.from_tet_mesh(verts, tets, pinned = pinned, geoms = [geom_l], config = cfg, nworld = 1)
            self.rest_tet[name] = verts.copy()

            d2 = np.sum((verts - hole_p[None]) ** 2, axis = -1)
            w = np.exp(-d2 / (0.0042 ** 2)).astype(np.float32)
            w *= (verts[:, 2] >= SKIN_TOP - 0.0040).astype(np.float32)
            w /= max(float(w.sum()), 1e-8)
            self.hole_weights[name] = mx.array(w[None, :, None])

            mid = mujoco.mj_name2id(mjm_vis, mujoco.mjtObj.mjOBJ_MESH, name)
            v0, nv = int(mjm_vis.mesh_vertadr[mid]), int(mjm_vis.mesh_vertnum[mid])
            n0, n_norm = int(mjm_vis.mesh_normaladr[mid]), int(mjm_vis.mesh_normalnum[mid])
            f0, nf = int(mjm_vis.mesh_faceadr[mid]), int(mjm_vis.mesh_facenum[mid])

            rest_v = mjm_vis.mesh_vert[v0 : v0 + nv].copy()
            uvw = np.clip((rest_v + pos_w[None] - lo[None]) / np.maximum(hi - lo, 1e-6)[None], 0., 0.9999)
            bore_gid = mujoco.mj_name2id(mjm_vis, mujoco.mjtObj.mjOBJ_GEOM, 'hole_bore_l_g' if side < 0 else 'hole_bore_r_g')

            self.lip_info[name] = dict(
                mid = mid,
                v0 = v0,
                nv = nv,
                n0 = n0,
                n_norm = n_norm,
                rest_v = rest_v,
                faces = mjm_vis.mesh_face[f0 : f0 + nf].copy(),
                uvw = uvw,
                hole_p = hole_p,
                hole_idx = int(np.argmin(d2)),
                bore_gid = bore_gid,
                bore_pos0 = mjm_vis.geom_pos[bore_gid].copy(),
                side = side,
            )

    @staticmethod
    def _build_lip_tets(pos_w: np.ndarray, nx: int, ny: int, nz: int, *, outer_side: int):
        lo = pos_w - np.array([LIP_HX, LIP_HY, LIP_HZ], dtype = np.float32)
        hi = pos_w + np.array([LIP_HX, LIP_HY, LIP_HZ], dtype = np.float32)
        X, Y, Z = np.meshgrid(np.linspace(lo[0], hi[0], nx), np.linspace(lo[1], hi[1], ny), np.linspace(lo[2], hi[2], nz), indexing = 'ij')
        verts = np.stack([X, Y, Z], axis = -1).reshape(-1, 3).astype(np.float32)

        vid = lambda i, j, k: (i * ny + j) * nz + k
        tets = []

        for i in range(nx - 1):
            for j in range(ny - 1):
                for k in range(nz - 1):
                    c000, c001, c010, c011, c100, c101, c110, c111 = (
                        vid(i + di, j + dj, k + dk) for di in (0, 1) for dj in (0, 1) for dk in (0, 1)
                    )
                    if (i + j + k) % 2 == 0:
                        tets.extend([[c000, c100, c110, c101], [c000, c110, c010, c011], [c000, c001, c101, c011], [c111, c101, c110, c011], [c000, c110, c101, c011]])
                    else:
                        tets.extend([[c100, c110, c010, c111], [c000, c100, c010, c001], [c100, c101, c111, c001], [c010, c011, c111, c001], [c100, c010, c111, c001]])

        outer_x = (verts[:, 0] >= hi[0] - 1e-4) if outer_side > 0 else (verts[:, 0] <= lo[0] + 1e-4)
        outer_y = (verts[:, 1] <= lo[1] + 1e-4) | (verts[:, 1] >= hi[1] - 1e-4)
        pinned = (verts[:, 2] <= lo[2] + 1e-4) | outer_x | outer_y
        return verts, np.asarray(tets, dtype = np.int32), pinned, lo, hi

    def _upload_mesh(self, ren: mujoco.Renderer, info: dict, verts: np.ndarray):
        v0, nv = info['v0'], info['nv']
        n0, n_norm = info['n0'], info['n_norm']
        self.mjm_vis.mesh_vert[v0 : v0 + nv] = verts
        self.mjm_vis.mesh_normal[n0 : n_norm + n0] = compute_normals(verts, info['faces'])
        mujoco.mjr_uploadMesh(self.mjm_vis, ren._mjr_context, info['mid'])

    def reset(self, ren: mujoco.Renderer | None = None, wound_off: np.ndarray | None = None):
        off = np.zeros(3, dtype = np.float32) if not exists(wound_off) else np.asarray(wound_off, dtype = np.float32)
        for eng in self.engines.values():
            eng.reset()

        if exists(ren):
            ren._gl_context.make_current()
            for info in self.lip_info.values():
                self.mjm_vis.geom_pos[info['bore_gid']] = info['bore_pos0'] + off
                self._upload_mesh(ren, info, info['rest_v'])

    def step_and_upload(
        self,
        ren: mujoco.Renderer,
        tip_w: np.ndarray,
        arc_mid_w: np.ndarray,
        tip_dir: np.ndarray,
        l_jaw_w: np.ndarray,
        *,
        wound_off: np.ndarray | None = None,
        passed_hole_1: bool = False,
        crossed_wound: bool = False,
        handed_off: bool = False,
    ) -> float:
        off = np.zeros(3, dtype = np.float32) if not exists(wound_off) else np.asarray(wound_off, dtype = np.float32)
        # Transform tool/needle positions into canonical wound-rest frame for NeDO FEM
        tip = np.asarray(tip_w, dtype = np.float32) - off
        arc = np.asarray(arc_mid_w, dtype = np.float32) - off
        t_hat = np.asarray(tip_dir, dtype = np.float32)
        t_hat = t_hat / max(float(np.linalg.norm(t_hat)), 1e-8)
        l_jaw = np.asarray(l_jaw_w, dtype = np.float32) - off

        max_disp = 0.
        ren._gl_context.make_current()

        for name, eng in self.engines.items():
            info = self.lip_info[name]
            g = eng.geom_scene.geoms[0]
            g.prev_pos = g.pos.copy()
            g.pos = l_jaw.copy()

            d_tip = float(np.linalg.norm(tip - info['hole_p']))
            d_arc = float(np.linalg.norm(arc - info['hole_p']))
            d_min = min(d_tip, d_arc)
            extra_fn = None

            if info['side'] > 0 and d_min < 0.0080 and tip[2] < SKIN_TOP + 0.003:
                gain = max(0., 1. - d_min / 0.0080)
                f_vec = mx.array(np.array([[[t_hat[0] * 1.2, t_hat[1] * 1.0, -3.5]]] * 1, dtype = np.float32) * gain) * self.hole_weights[name]
                extra_fn = lambda x, _xp, _f = f_vec: -mx.sum(_f * x)
            elif info['side'] < 0 and (passed_hole_1 or crossed_wound or handed_off) and d_min < 0.0120:
                lifting = (arc[2] < SKIN_TOP + 0.008) and (t_hat[2] > 0.10 or handed_off)
                if lifting:
                    gain = max(0.30, 1. - d_min / 0.0120)
                    f_vec = mx.array(np.array([[[-0.9 * gain, t_hat[1] * 0.6 * gain, 4.8 * gain]]], dtype = np.float32)) * self.hole_weights[name]
                    extra_fn = lambda x, _xp, _f = f_vec: -mx.sum(_f * x)

            eng.step(1, extra_energy_fn = extra_fn, evaluate = True)
            pos_def, _ = eng.get_state()
            disp_flat = pos_def[0] - self.rest_tet[name]
            dg = disp_flat.reshape(self.nx, self.ny, self.nz, 3)
            max_disp = max(max_disp, float(np.linalg.norm(dg, axis = -1).max()))

            disp_bore = disp_flat[info['hole_idx']].copy()
            disp_bore[2] = disp_bore[2] * 0.72 - 0.00025
            self.mjm_vis.geom_pos[info['bore_gid']] = info['bore_pos0'] + off + disp_bore

            uvw = info['uvw']
            fx, fy, fz = uvw[:, 0] * (self.nx - 1), uvw[:, 1] * (self.ny - 1), uvw[:, 2] * (self.nz - 1)
            ix, iy, iz = (np.clip(np.floor(f).astype(np.int32), 0, n - 2) for f, n in ((fx, self.nx), (fy, self.ny), (fz, self.nz)))
            tx, ty, tz = (fx - ix)[:, None], (fy - iy)[:, None], (fz - iz)[:, None]

            c0 = (dg[ix, iy, iz] * (1. - tx) + dg[ix + 1, iy, iz] * tx) * (1. - ty) + (dg[ix, iy + 1, iz] * (1. - tx) + dg[ix + 1, iy + 1, iz] * tx) * ty
            c1 = (dg[ix, iy, iz + 1] * (1. - tx) + dg[ix + 1, iy, iz + 1] * tx) * (1. - ty) + (dg[ix, iy + 1, iz + 1] * (1. - tx) + dg[ix + 1, iy + 1, iz + 1] * tx) * ty
            self._upload_mesh(ren, info, (info['rest_v'] + c0 * (1. - tz) + c1 * tz).astype(np.float32))

        return max_disp * 1000.

# 4-panel pbr video renderer

def apply_hud(img: np.ndarray, label: str, *, success: bool = False) -> np.ndarray:
    h, w, _ = img.shape
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - w * 0.5) / (w * 0.5)) ** 2 + ((yy - h * 0.5) / (h * 0.5)) ** 2
    vig = np.clip(1. - 0.32 * np.maximum(r2 - 0.62, 0.), 0.20, 1.)[..., None]

    pil = Image.fromarray(np.clip(img.astype(np.float32) * vig, 0, 255).astype(np.uint8), mode = 'RGB')
    draw = ImageDraw.Draw(pil, 'RGBA')
    outline, fill = ((75, 225, 130, 220), (16, 48, 28, 200)) if success else ((120, 145, 180, 185), (14, 18, 28, 185))
    draw.rectangle([6, 6, min(w - 6, 12 + len(label) * 7), 25], fill = fill, outline = outline)
    draw.text((12, 9), label, fill = (238, 248, 242, 255))
    return np.array(pil)

@torch.no_grad()
def record_native_video(
    policy,
    video_path: Path,
    *,
    max_steps: int = 180,
    substeps: int = 5,
    hole_half: float = HOLE_COL_HALF,
    w: float = 1.,
    task: str = 'bimanual',
    wound_dr: bool = True,
    wide_dr: bool = True,
    n_episodes: int = 4,
    seed: int = 999,
    webp_path: Path | None = None,
) -> float:
    env = BimanualSutureEnv(n_envs = 1, max_steps = max_steps, substeps = substeps, hole_half = hole_half, task = task)
    mjm_vis = mujoco.MjModel.from_xml_string(build_suture_xml(visual = True, hole_half = hole_half), assets = build_mj_assets())
    mjd_vis = mujoco.MjData(mjm_vis)
    ren = mujoco.Renderer(mjm_vis, height = 288, width = 384)
    skin_nedo = DeformablePigskinNeDO(mjm_vis)

    vis_skin_gids = np.array([mujoco.mj_name2id(mjm_vis, mujoco.mjtObj.mjOBJ_GEOM, n) for n in SKIN_VIS_NAMES], dtype = np.int32)
    base_vis_pos = mjm_vis.geom_pos.copy()

    rng = np.random.default_rng(seed)
    all_frames, best_frames, best_ok, n_ok = [], [], False, 0

    for ep in range(n_episodes):
        obs = env.reset_all(lambda: (0, sample_reset_state(rng, w = w, task = task, wound_dr = wound_dr, wide_dr = wide_dr)))
        woff = env.wound_off[0].copy()
        mjm_vis.geom_pos[:] = base_vis_pos
        mjm_vis.geom_pos[vis_skin_gids] += woff[None]
        skin_nedo.reset(ren, wound_off = woff)
        ep_frames, ep_ok = [], False

        def render_quad(step_i: int, def_mm: float, geo: dict[str, np.ndarray], done: bool) -> np.ndarray:
            mjd_vis.qpos[:] = env.qpos[0]
            mujoco.mj_forward(mjm_vis, mjd_vis)
            if done:
                tag = 'EXTRACTED (BIMANUAL)!' if task in ('bimanual', 'handoff') else 'THREADED BOTH HOLES!'
            elif bool(geo['handed_off'][0]):
                tag = 'L-FORCEPS PULL-THROUGH'
            elif bool(geo['exited_hole_2'][0]):
                tag = 'HOLE 2 EXIT -> HANDOFF'
            elif bool(geo['crossed_wound'][0]):
                tag = 'HOLE 1 -> WOUND'
            elif bool(geo['passed_hole_1'][0]):
                tag = 'HOLE 1 ENTERED'
            elif bool(geo['r_held'][0]):
                tag = 'R-DRIVER HELD'
            else:
                tag = 'APPROACH & PICK'

            cams = (
                ('endo_left', f'Endoscope | Ep {ep + 1} t={step_i:03d} | {tag}'),
                ('closeup', f'Macro Two-Hole Bite | NeDO Def={def_mm:.1f}mm'),
                ('wrist_l', 'Left Wrist Cam (Fenestrated Bipolar Forceps)'),
                ('wrist_r', 'Right Wrist Cam (Large Needle Driver)'),
            )
            panels = []
            for cam, title in cams:
                ren.update_scene(mjd_vis, camera = cam)
                panels.append(apply_hud(ren.render(), title, success = done))
            return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])

        geo0 = env.geometry(env.qpos, update_progress = False)
        ep_frames.append(render_quad(0, 0., geo0, False))

        # Render every 2nd substep (smooth 25 fps, concise mp4/webp size)
        for t in range(1, max_steps + 1):
            act, _, _ = policy.act(torch.from_numpy(obs), deterministic = True)
            env.ctrl = apply_bimanual_delta(env.ctrl, act.numpy())
            bad_step, goal = False, False

            for s_i in range(substeps):
                qp, qv = env.eng.step_np(ctrl = env.ctrl, substeps = 1)
                if not (np.all(np.isfinite(qp)) and np.all(np.isfinite(qv))):
                    bad_step = True
                    break

                env.qpos, env.qvel = qp, qv
                geo = env.geometry(env.qpos, update_progress = (s_i == substeps - 1))
                goal = bool(geo['threaded'][0])

                near_skin = (geo['tip_w'][0, 2] < SKIN_TOP + 0.015) or (geo['arc_mid_w'][0, 2] < SKIN_TOP + 0.012) or (geo['l_pinch'][0, 2] < SKIN_TOP + 0.010)
                def_mm = skin_nedo.step_and_upload(
                    ren, geo['tip_w'][0], geo['arc_mid_w'][0], geo['tip_dir'][0], geo['l_pinch'][0],
                    wound_off = woff,
                    passed_hole_1 = bool(geo['passed_hole_1'][0]),
                    crossed_wound = bool(geo['crossed_wound'][0]),
                    handed_off = bool(geo['handed_off'][0]),
                ) if near_skin else 0.

                if s_i in (1, substeps - 1) or goal:
                    ep_frames.append(render_quad(t, def_mm, geo, goal))

            if bad_step:
                break

            obs = env.get_obs(geo)
            if goal:
                ep_ok = True
                for _ in range(12):
                    def_mm = skin_nedo.step_and_upload(
                        ren, geo['tip_w'][0], geo['arc_mid_w'][0], geo['tip_dir'][0], geo['l_pinch'][0],
                        wound_off = woff, passed_hole_1 = True, crossed_wound = True, handed_off = bool(geo['handed_off'][0]),
                    )
                    ep_frames.append(render_quad(t, def_mm, geo, True))
                break

        n_ok += int(ep_ok)
        if (ep_ok and (not best_ok or len(ep_frames) < len(best_frames))) or (not best_ok and not best_frames):
            best_frames, best_ok = ep_frames, ep_ok
        all_frames.extend(ep_frames)

    ren.close()
    video_path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(str(video_path), all_frames, fps = 25, codec = 'libx264', quality = 8)

    if exists(webp_path) and best_frames:
        webp_path.parent.mkdir(parents = True, exist_ok = True)
        pil_frames = [Image.fromarray(f) for f in best_frames]
        pil_frames[0].save(str(webp_path), save_all = True, append_images = pil_frames[1:], duration = 65, loop = 0, quality = 86)

    return n_ok / max(n_episodes, 1)
