"""4-panel MuJoCo PBR video renderer for live bimanual dVRK EndoWrist knot-tying & pig-skin stitching."""

from __future__ import annotations

import math
from pathlib import Path

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image
import torch

from suture_warp.assets import SKIN_TOP, build_mj_assets, build_suture_xml, compute_normals, exists
from suture_warp.env import mat_to_quat
from suture_warp.knot_composer import (
    BatchedSkillComposerEnv,
    HierarchicalComposerPolicy,
    KnotActorCritic,
    KnotSkillBank,
)
from suture_warp.knot_env import (
    BimanualKnotEnv,
    sample_atomic_reset_state,
    sample_compose_reset_state,
    verify_topo_target,
)
from suture_warp.knot_physics import N_NODES, is_threaded_through_skin_batch
from suture_warp.render import apply_hud
from suture_warp.topology import KnotAnalysis, classify_knot

# constants

TAIL_SPLIT = 18
TUBE_SIDES = 10
TUBE_RADIUS = 0.00088

# dynamic swept-tube suture mesh helpers

def _to_obj(verts: np.ndarray, faces: np.ndarray) -> bytes:
    lines = [f'v {x:.6f} {y:.6f} {z:.6f}' for x, y, z in verts]
    lines += [f'f {int(a) + 1} {int(b) + 1} {int(c) + 1}' for a, b, c in faces]
    return ('\n'.join(lines) + '\n').encode()


def _catmull_rom_upsample(pts: np.ndarray, sub: int = 2) -> np.ndarray:
    p = np.asarray(pts, dtype = np.float64)
    if len(p) < 3 or sub <= 1:
        return p
    pad = np.vstack([2.0 * p[0] - p[1], p, 2.0 * p[-1] - p[-2]])
    p0, p1, p2, p3 = pad[:-3], pad[1:-2], pad[2:-1], pad[3:]
    m1, m2 = 0.35 * (p2 - p0), 0.35 * (p3 - p1)
    t = np.arange(1, sub + 1, dtype = np.float64) / float(sub)
    t2, t3 = t * t, t * t * t
    segs = (
        (2. * t3 - 3. * t2 + 1.)[None, :, None] * p1[:, None]
        + (t3 - 2. * t2 + t)[None, :, None] * m1[:, None]
        + (-2. * t3 + 3. * t2)[None, :, None] * p2[:, None]
        + (t3 - t2)[None, :, None] * m2[:, None]
    )
    return np.vstack([p[:1], segs.reshape(-1, 3)])


def _sweep_tube_verts_faces(
    pts: np.ndarray,
    radius: float = TUBE_RADIUS,
    sides: int = TUBE_SIDES,
) -> tuple[np.ndarray, np.ndarray]:
    """Build smooth Bishop-frame swept cylinder mesh `(verts, faces)` around a Catmull-Rom polyline."""
    p = _catmull_rom_upsample(pts, sub = 2)
    n = len(p)
    tang = np.zeros_like(p)
    tang[0], tang[-1] = p[1] - p[0], p[-1] - p[-2]
    if n > 2:
        tang[1:-1] = p[2:] - p[:-2]
    tang /= np.maximum(np.linalg.norm(tang, axis = -1, keepdims = True), 1e-8)

    ref = np.array([0., 0., 1.]) if abs(tang[0, 2]) < 0.9 else np.array([1., 0., 0.])
    n0 = np.cross(tang[0], ref)
    normals = np.zeros_like(p)
    normals[0] = n0 / max(float(np.linalg.norm(n0)), 1e-8)
    for i in range(1, n):
        v = normals[i - 1] - float(np.dot(normals[i - 1], tang[i])) * tang[i]
        vn = float(np.linalg.norm(v))
        if vn < 1e-6:
            v = np.cross(tang[i], np.array([0., 1., 0.]) if abs(tang[i, 1]) < 0.9 else np.array([1., 0., 0.]))
            vn = max(float(np.linalg.norm(v)), 1e-8)
        normals[i] = v / vn
    binormals = np.cross(tang, normals)

    ang = np.linspace(0., 2. * math.pi, sides, endpoint = False)
    ring = np.cos(ang)[None, :, None] * normals[:, None, :] + np.sin(ang)[None, :, None] * binormals[:, None, :]
    verts = np.vstack([(p[:, None, :] + radius * ring).reshape(-1, 3), p[:1], p[-1:]]).astype(np.float32)

    i_idx = np.arange(n - 1)[:, None] * sides
    s_idx = np.arange(sides)[None, :]
    sn_idx = (s_idx + 1) % sides
    b0, b1 = i_idx + s_idx, i_idx + sides + s_idx
    b0n, b1n = i_idx + sn_idx, i_idx + sides + sn_idx
    side_faces = np.stack([np.stack([b0, b1, b1n], -1), np.stack([b0, b1n, b0n], -1)], -2).reshape(-1, 3)

    s = np.arange(sides)
    sn = (s + 1) % sides
    cap0 = np.column_stack([np.full(sides, n * sides), sn, s])
    cap1 = np.column_stack([np.full(sides, n * sides + 1), (n - 1) * sides + s, (n - 1) * sides + sn])
    return verts, np.vstack([side_faces, cap0, cap1]).astype(np.int32)


# PBR scene & rollout recorders

class DynamicSuturePBRScene:
    """MuJoCo PBR scene with live GPU-uploaded dual-colored braided suture + dVRK EndoWrists."""

    def __init__(self, height: int = 288, width: int = 384):
        pts_init = np.column_stack([
            np.linspace(-0.04, 0.04, N_NODES), np.zeros(N_NODES), np.full(N_NODES, SKIN_TOP + 0.025),
        ]).astype(np.float32)
        v_tail, f_tail = _sweep_tube_verts_faces(pts_init[:TAIL_SPLIT + 1])
        v_work, f_work = _sweep_tube_verts_faces(pts_init[TAIL_SPLIT:])

        assets = build_mj_assets()
        assets['knot_tail.obj'] = _to_obj(v_tail, f_tail)
        assets['knot_work.obj'] = _to_obj(v_work, f_work)

        xml = build_suture_xml(visual = True)
        xml = xml.replace(
            '<geom name="suture_mesh" type="mesh" mesh="suture_tail" '
            'material="suture_thread" contype="0" conaffinity="0"/>',
            '',
        )
        xml = xml.replace(
            '<material name="suture_thread"',
            '<material name="knot_tail_mat" rgba="0.98 0.72 0.14 1" specular="0.65" shininess="0.62"/>\n'
            '    <material name="knot_work_mat" rgba="0.32 0.42 0.96 1" specular="0.65" shininess="0.62"/>\n'
            '    <material name="suture_thread"',
        )
        xml = xml.replace(
            '</asset>',
            '    <mesh name="knot_tail" file="knot_tail.obj"/>\n'
            '    <mesh name="knot_work" file="knot_work.obj"/>\n  </asset>',
        )
        xml = xml.replace(
            '<camera name="closeup"',
            '<camera name="closeup_knot" pos="-0.014 -0.090 0.072" xyaxes="1 0 0 0 0.36 0.933" fovy="40"/>\n'
            '    <camera name="top_knot" pos="-0.014 -0.058 0.118" xyaxes="1 0 0 0 0.78 0.625" fovy="40"/>\n'
            '    <geom name="knot_tail_g" type="mesh" mesh="knot_tail" material="knot_tail_mat" contype="0" conaffinity="0"/>\n'
            '    <geom name="knot_work_g" type="mesh" mesh="knot_work" material="knot_work_mat" contype="0" conaffinity="0"/>\n'
            '    <camera name="closeup"',
        )

        self.mjm = mujoco.MjModel.from_xml_string(xml, assets = assets)
        for gname, mname in (('knot_tail_g', 'knot_tail'), ('knot_work_g', 'knot_work')):
            gid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_GEOM, gname)
            mid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_MESH, mname)
            self.mjm.geom_pos[gid] = self.mjm.mesh_pos[mid] = 0.0
            self.mjm.geom_quat[gid] = self.mjm.mesh_quat[mid] = [1.0, 0.0, 0.0, 0.0]

        self.mjd = mujoco.MjData(self.mjm)
        self.ren = mujoco.Renderer(self.mjm, height = height, width = width)
        self.mesh_info = {}
        for name, faces in (('knot_tail', f_tail), ('knot_work', f_work)):
            mid = mujoco.mj_name2id(self.mjm, mujoco.mjtObj.mjOBJ_MESH, name)
            self.mesh_info[name] = dict(
                mid = mid,
                v0 = int(self.mjm.mesh_vertadr[mid]), nv = int(self.mjm.mesh_vertnum[mid]),
                n0 = int(self.mjm.mesh_normaladr[mid]), n_norm = int(self.mjm.mesh_normalnum[mid]),
                faces = faces,
            )

    def _upload(self, name: str, pts: np.ndarray):
        info = self.mesh_info[name]
        verts, _ = _sweep_tube_verts_faces(pts)
        self.mjm.mesh_vert[info['v0'] : info['v0'] + info['nv']] = verts
        self.mjm.mesh_normal[info['n0'] : info['n0'] + info['n_norm']] = compute_normals(verts, info['faces'])
        mujoco.mjr_uploadMesh(self.mjm, self.ren._mjr_context, info['mid'])

    def render_quad(
        self,
        ctrl16: np.ndarray,
        suture_pts: np.ndarray,
        *,
        header_tl: str,
        header_tr: str,
        success: bool = False,
        needle_pos: np.ndarray | None = None,
        needle_mat: np.ndarray | None = None,
    ) -> np.ndarray:
        self.ren._gl_context.make_current()
        self._upload('knot_tail', suture_pts[:TAIL_SPLIT + 1])
        self._upload('knot_work', suture_pts[TAIL_SPLIT:])

        self.mjd.qpos[:16] = np.asarray(ctrl16, dtype = np.float64)
        if exists(needle_pos) and exists(needle_mat):
            self.mjd.qpos[16:19] = np.asarray(needle_pos, dtype = np.float64)
            self.mjd.qpos[19:23] = mat_to_quat(needle_mat)
        else:
            self.mjd.qpos[16:19], self.mjd.qpos[19:23] = [0., 0., -1.], [1., 0., 0., 0.]
        mujoco.mj_forward(self.mjm, self.mjd)

        cams = (
            ('closeup_knot', header_tl),
            ('top_knot', header_tr),
            ('wrist_l', 'Left Wrist Cam (EndoWrist)'),
            ('wrist_r', 'Right Wrist Cam (EndoWrist)'),
        )
        panels = []
        for cam, title in cams:
            self.ren.update_scene(self.mjd, camera = cam)
            panels.append(apply_hud(self.ren.render(), title, success = success))
        return np.vstack([np.hstack(panels[:2]), np.hstack(panels[2:])])


def _render_episode_frames(
    scene: DynamicSuturePBRScene,
    cenv: BatchedSkillComposerEnv,
    manager: HierarchicalComposerPolicy,
    rng: np.random.Generator,
    *,
    target_topo: str,
    max_macro_steps: int,
    w: float,
    dr: bool,
    ep_label: str,
) -> tuple[list[np.ndarray], bool, KnotAnalysis, int]:
    """Run one learned-composer episode + open-jaw post-release lift & settle verification."""
    hi_obs = cenv.reset_all(lambda: (0, sample_compose_reset_state(rng, w = w, target_topo = target_topo, dr = dr)))
    ep_frames: list[np.ndarray] = []
    step_counter, cinch_won = [0], [False]
    last_ka = [KnotAnalysis('unknot', 0, 1, (1,), 0, 0.0, 0.0)]

    ep_frames.extend([scene.render_quad(
        cenv.env.ctrl[0], cenv.env.sim.pos[0],
        header_tl = f'{ep_label} | START (w={w:.2f}) | t=000',
        header_tr = 'Alexander Delta(t) = (1,) | unknot',
    )] * 10)

    for _ in range(max_macro_steps):
        hi_act = manager.act(torch.from_numpy(hi_obs), deterministic = True)[0]

        def on_low(_k: int, info: dict):
            step_counter[0] += 1
            if info['won'] or step_counter[0] % 6 == 0:
                last_ka[0] = classify_knot(info['pos'])
            ka = last_ka[0]
            mir_tag = ' [MIR]' if info['mirror'] else ''
            frame = scene.render_quad(
                info['ctrl'], info['pos'],
                header_tl = f'{ep_label} | T1:{info["skill_name"].upper()}{mir_tag} t={step_counter[0]:03d}',
                header_tr = f'Delta={ka.alexander_poly} | {ka.knot_type} (w={ka.writhe:+d})',
                success = bool(info['won']),
            )
            ep_frames.append(frame)
            if info['won'] and not cinch_won[0]:
                cinch_won[0] = True
                ep_frames.extend([frame] * 10)

        hi_obs, rew, dones, _ = cenv.step(hi_act.numpy(), draw_fn = None, auto_reset = False, on_low_step = on_low)
        if rew[0] > 0.5 or dones[0]:
            break

    settle_steps = 24

    def on_release_step(k: int, ctrl0: np.ndarray, pos0: np.ndarray):
        if k % 4 == 0 or k == settle_steps:
            last_ka[0] = classify_knot(pos0)
        ka = last_ka[0]
        ep_frames.append(scene.render_quad(
            ctrl0, pos0,
            header_tl = f'{ep_label} | POST-RELEASE OPEN & LIFT ({k:02d}/{settle_steps})',
            header_tr = f'Delta={ka.alexander_poly} | {ka.knot_type} r={ka.knot_radius * 1e3:.1f}mm',
        ))

    env = cenv.env
    ka_rel, tun = env.verify_post_release(0, settle_steps = settle_steps, lift_z = 0.018, on_step = on_release_step)
    in_skin = bool(is_threaded_through_skin_batch(env.sim.pos[0], env.dermal_xy[0])) if env.dermal_on[0] else True
    ok_rel = (tun == 0) and verify_topo_target(ka_rel, target_topo) and in_skin
    skin_tag = ' + IN PIG SKIN' if (env.dermal_on[0] and in_skin) else ''
    ep_frames.extend([scene.render_quad(
        env.ctrl[0], env.sim.pos[0],
        header_tl = f'{ep_label} | {"LOCKED VERIFIED" + skin_tag if ok_rel else "UNVERIFIED"} | tun={tun}',
        header_tr = f'Delta={ka_rel.alexander_poly} | {ka_rel.knot_type} r={ka_rel.knot_radius * 1e3:.1f}mm',
        success = ok_rel,
    )] * 22)
    return ep_frames, ok_rel, ka_rel, tun


@torch.no_grad()
def _render_skin_stitch_frames(
    scene: DynamicSuturePBRScene,
    stitch_policy: KnotActorCritic,
    rng: np.random.Generator,
    *,
    w: float = 1.0,
    max_steps: int = 160,
    dr: bool = True,
    ep_label: str = 'PIG-SKIN STITCH',
    stride: int = 1,
) -> tuple[list[np.ndarray], bool]:
    """Render one live `skin_stitch` rollout driving curved CT-1 needle + suture through both pig-skin holes."""
    env = BimanualKnotEnv(n_envs = 1, max_steps = max_steps, task = 'skin_stitch')
    obs = env.reset_all(lambda: (0, sample_atomic_reset_state(rng, w = w, skill = 'skin_stitch', dr = dr)))
    frames = [scene.render_quad(
        env.ctrl[0], env.sim.pos[0],
        header_tl = f'{ep_label} | START (w={w:.2f}, UNTHREADED)',
        header_tr = '2.4 mm Dermal Holes | 0% threaded',
        needle_pos = env.needle_pos[0], needle_mat = env.needle_mat[0],
    )] * 8

    won = False
    for step in range(1, max_steps + 1):
        act = stitch_policy.act(torch.from_numpy(obs), deterministic = True)[0]
        obs, rew, done, _ = env.step(act.numpy(), auto_reset = False)
        in_skin = bool(is_threaded_through_skin_batch(env.sim.pos[0], env.dermal_xy[0]))
        phase = 'EXTRACT & PULL' if int(env.needle_holder[0]) == 1 else 'DRIVE HOLE L -> R'
        won = bool(rew[0] > 0.5)
        if step % stride == 0 or won or done[0]:
            frame = scene.render_quad(
                env.ctrl[0], env.sim.pos[0],
                header_tl = f'{ep_label} | {phase} t={step:03d}',
                header_tr = f'In Pig Skin: {"YES" if in_skin else "PASSING"} | tun={int(env.ep_tunnels[0])}',
                success = won, needle_pos = env.needle_pos[0], needle_mat = env.needle_mat[0],
            )
            frames.append(frame)
        if won or done[0]:
            frames.extend([frame] * (16 if won else 10))
            break
    return frames, won


def _save_video_and_webp(
    frames: list[np.ndarray],
    video_path: Path,
    webp_path: Path | None,
    *,
    fps: int,
    webp_frames: list[np.ndarray] | None = None,
    duration_ms: int = 100,
):
    video_path.parent.mkdir(parents = True, exist_ok = True)
    imageio.mimsave(str(video_path), frames, fps = fps, macro_block_size = 1)
    src = webp_frames if exists(webp_frames) else frames
    if exists(webp_path) and src:
        webp_path.parent.mkdir(parents = True, exist_ok = True)
        stride = max(2, len(src) // 180)
        imgs = [Image.fromarray(f).resize((640, 480), Image.LANCZOS) for f in src[::stride]]
        imgs[0].save(
            str(webp_path), save_all = True, append_images = imgs[1:],
            duration = duration_ms, loop = 0, quality = 85,
        )


@torch.no_grad()
def record_composer_video(
    manager: HierarchicalComposerPolicy,
    skill_bank: KnotSkillBank,
    video_path: Path,
    *,
    target_topo: str = 'overhand',
    max_macro_steps: int = 16,
    macro_k: int = 8,
    w: float = 1.0,
    n_episodes: int = 3,
    seed: int = 999,
    webp_path: Path | None = None,
    dr: bool = True,
) -> float:
    """Render 4-panel MuJoCo PBR showcase video of a single E2E Learned Skill Composer."""
    cenv = BatchedSkillComposerEnv(
        skill_bank, n_envs = 1, max_macro_steps = max_macro_steps,
        macro_k = macro_k, target_topo = target_topo, deterministic_low = True,
    )
    scene = DynamicSuturePBRScene(height = 360, width = 480)
    rng = np.random.default_rng(seed)

    all_frames, best_frames, best_ok, n_ok = [], [], False, 0
    for ep in range(n_episodes):
        ep_frames, ok_rel, _, _ = _render_episode_frames(
            scene, cenv, manager, rng, target_topo = target_topo, max_macro_steps = max_macro_steps,
            w = w, dr = dr, ep_label = f'{target_topo.upper()} #{ep + 1}',
        )
        n_ok += int(ok_rel)
        if (ok_rel and (not best_ok or len(ep_frames) < len(best_frames))) or (not best_ok and not best_frames):
            best_frames, best_ok = ep_frames, ok_rel
        all_frames.extend(ep_frames)

    _save_video_and_webp(all_frames, video_path, webp_path, fps = 30, webp_frames = best_frames, duration_ms = 66)
    return n_ok / max(n_episodes, 1)


@torch.no_grad()
def record_training_stages_video(
    stitch_stages: list[tuple[str, KnotActorCritic]],
    composer_tracks: list[tuple[str, list[tuple[str, HierarchicalComposerPolicy]]]],
    skill_bank: KnotSkillBank,
    video_path: Path,
    *,
    macro_k: int = 8,
    max_macro_steps: int = 16,
    w: float = 1.0,
    seed: int = 2026,
    webp_path: Path | None = None,
    dr: bool = True,
) -> dict[str, bool]:
    """Render un-cherry-picked training progression (Early -> Mid -> Final) on the exact same DR seed per task."""
    scene = DynamicSuturePBRScene(height = 360, width = 480)
    all_frames: list[np.ndarray] = []
    outcomes: dict[str, bool] = {}

    for i, (label, pol) in enumerate(stitch_stages):
        is_last = i == len(stitch_stages) - 1
        fs, ok = _render_skin_stitch_frames(
            scene, pol, np.random.default_rng(seed), w = w,
            max_steps = 160 if is_last else 75, dr = dr, ep_label = label, stride = 1 if is_last else 2,
        )
        outcomes[label] = ok
        all_frames.extend(fs)

    for target_topo, stages in composer_tracks:
        for i, (label, mgr) in enumerate(stages):
            is_last = i == len(stages) - 1
            m_steps = max_macro_steps if is_last else min(max_macro_steps, 8)
            cenv = BatchedSkillComposerEnv(
                skill_bank, n_envs = 1, max_macro_steps = m_steps,
                macro_k = macro_k, target_topo = target_topo, deterministic_low = True,
            )
            fs, ok_rel, _, _ = _render_episode_frames(
                scene, cenv, mgr, np.random.default_rng(seed),
                target_topo = target_topo, max_macro_steps = m_steps, w = w, dr = dr, ep_label = label,
            )
            outcomes[label] = ok_rel
            all_frames.extend(fs if is_last else fs[::2])

    _save_video_and_webp(all_frames, video_path, webp_path, fps = 16, duration_ms = 100)
    return outcomes
