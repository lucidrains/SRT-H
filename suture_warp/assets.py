from __future__ import annotations

import io
import math
from functools import partial

import numpy as np
from PIL import Image

# helpers

def exists(v):
    return v is not None

def default(v, d):
    return v if exists(v) else d

def unit(v: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    return v / max(float(np.linalg.norm(v)), eps)

def smoothstep(x: np.ndarray) -> np.ndarray:
    return x * x * (3. - 2. * x)

def png_bytes(rgb: np.ndarray) -> bytes:
    buf = io.BytesIO()
    arr = (np.clip(rgb, 0., 1.) * 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb
    Image.fromarray(arr, mode = 'RGB').save(buf, format = 'PNG')
    return buf.getvalue()

# scene & surgical geometry constants (SI meters)

ARC_R = 0.0115
ARC_START_DEG = 108.
ARC_END_DEG = -82.
WIRE_R = 0.00115
NEEDLE_SKIN_R = 0.00085          # skin/table collision radius (prevents tunneling past box face on fast contact)
NEEDLE_GRIP_R = 0.00112          # jaw-only serration grip envelope (zero skin/table contact)

_phys_ang = np.radians(np.linspace(ARC_START_DEG, ARC_END_DEG, 8))
_phys_raw = np.column_stack([ARC_R * np.cos(_phys_ang), ARC_R * np.sin(_phys_ang)])
NEEDLE_CENTER = _phys_raw.mean(axis = 0)
NEEDLE_PTS = _phys_raw - NEEDLE_CENTER

# Surgical 1/5-from-swage right hold (keeps right jaw clear of skin when tip protrudes +6-8 mm out of Hole 2)
# and distal left handoff hold (8 deg behind sharp point so forceps grasps cleanly without touching tip)
R_GRASP_DEG = 88.
L_GRASP_DEG = -74.
_grasp_ang = math.radians(R_GRASP_DEG)
_l_grasp_ang = math.radians(L_GRASP_DEG)

GRASP_LOCAL = np.array([
    ARC_R * math.cos(_grasp_ang) - NEEDLE_CENTER[0],
    ARC_R * math.sin(_grasp_ang) - NEEDLE_CENTER[1],
    0.,
], dtype = np.float32)
GRASP_TAN_LOCAL = np.array([math.sin(_grasp_ang), -math.cos(_grasp_ang), 0.], dtype = np.float32)

L_GRASP_LOCAL = np.array([
    ARC_R * math.cos(_l_grasp_ang) - NEEDLE_CENTER[0],
    ARC_R * math.sin(_l_grasp_ang) - NEEDLE_CENTER[1],
    0.,
], dtype = np.float32)
L_GRASP_TAN_LOCAL = np.array([math.sin(_l_grasp_ang), -math.cos(_l_grasp_ang), 0.], dtype = np.float32)

SWAGE_LOCAL = np.array([NEEDLE_PTS[0, 0], NEEDLE_PTS[0, 1], 0.], dtype = np.float32)
ARC_MID_LOCAL = np.array([NEEDLE_PTS[4, 0], NEEDLE_PTS[4, 1], 0.], dtype = np.float32)
TIP_LOCAL = np.array([NEEDLE_PTS[-1, 0], NEEDLE_PTS[-1, 1], 0.], dtype = np.float32)
TIP_DIR_LOCAL = unit(np.array([
    NEEDLE_PTS[-1, 0] - NEEDLE_PTS[-2, 0],
    NEEDLE_PTS[-1, 1] - NEEDLE_PTS[-2, 1],
    0.,
])).astype(np.float32)

CLEVIS_LEN = 0.0055             # 2-stage EndoWrist pitch-to-yaw axle offset
JAW_PINCH_Z = 0.0098
RCM_LEFT = np.array([-0.115, -0.095, 0.145], dtype = np.float64)
RCM_RIGHT = np.array([+0.115, -0.095, 0.145], dtype = np.float64)

SKIN_CENTER = np.array([-0.018, 0., 0.0095], dtype = np.float32)
SKIN_HALF = np.array([0.031, 0.036, 0.0095], dtype = np.float32)
SKIN_TOP = float(2. * SKIN_CENTER[2])

LIP_HX, LIP_HY, LIP_HZ, LIP_Z0 = 0.0145, 0.0340, 0.0062, 0.0132
LIP_L_POS = np.array([float(SKIN_CENTER[0]) - 0.0156, float(SKIN_CENTER[1]), LIP_Z0], dtype = np.float32)
LIP_R_POS = np.array([float(SKIN_CENTER[0]) + 0.0156, float(SKIN_CENTER[1]), LIP_Z0], dtype = np.float32)

# Two crisp surgical holes matched exactly to the CT-1 circular arc chord (19.2 mm span -> 0.0 mm lateral drift!)
# With ARC_R = 11.5 mm and HOLE_DX = 9.6 mm, the circle centered at SKIN_TOP + sqrt(R^2 - HOLE_DX^2) = 25.33 mm
# enters Hole 1 dead-center, clears BRIDGE_BOT_Z = 17.0 mm underneath with zero corner clipping, and exits Hole 2 dead-center.
HOLE_DX = 0.0096
HOLE_R_POS = np.array([float(SKIN_CENTER[0]) + HOLE_DX, float(SKIN_CENTER[1]), SKIN_TOP], dtype = np.float32)
HOLE_L_POS = np.array([float(SKIN_CENTER[0]) - HOLE_DX, float(SKIN_CENTER[1]), SKIN_TOP], dtype = np.float32)
HOLE_VIS_R = 0.00145            # tiny crisp 2.9 mm circular dermal ostium
HOLE_COL_HALF = 0.0024          # tight target collision half-width (matched to tiny visible hole)
HOLE_SCHEDULE = (0.0052, 0.0036, 0.0024)  # coarse-to-fine hole-shrinking curriculum (m)
TUNNEL_FLOOR_Z = 0.0095         # firm subcutaneous base beneath the deep curved needle arc
BRIDGE_BOT_Z = 0.0172           # 1.8 mm firm upper dermal bridge (zero arc clipping even at 2.4 mm holes)

SKIN_COL_NAMES = (
    'skin_base',
    'skin_front',
    'skin_back',
    'skin_outer_r',
    'skin_outer_l',
    'skin_bridge_r',
    'skin_bridge_l',
)

SKIN_VIS_NAMES = (
    *SKIN_COL_NAMES,
    'tray_base',
    'subcut_fat',
    'wound_bed_g',
    'pigskin_lip_l',
    'pigskin_lip_r',
    'hole_bore_l_g',
    'hole_bore_r_g',
)

# obj mesh primitives

def compute_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])

    for k in range(3):
        np.add.at(vn, faces[:, k], fn)

    norms = np.linalg.norm(vn, axis = -1, keepdims = True)
    fallback = np.array([0., 0., 1.], dtype = verts.dtype)
    return np.where(norms > 1e-12, vn / np.maximum(norms, 1e-12), fallback)

def pack_obj(verts: np.ndarray, faces: np.ndarray, uvs: np.ndarray | None = None) -> bytes:
    v = np.asarray(verts, dtype = np.float64)
    f = np.asarray(faces, dtype = np.int32)
    vn = compute_normals(v, f)

    lines = [f'v {x:.6f} {y:.6f} {z:.6f}' for x, y, z in v]
    lines += [f'vn {x:.6f} {y:.6f} {z:.6f}' for x, y, z in vn]

    if exists(uvs):
        lines += [f'vt {u:.5f} {t:.5f}' for u, t in np.asarray(uvs, dtype = np.float64)]
        lines += [f'f {a+1}/{a+1}/{a+1} {b+1}/{b+1}/{b+1} {c+1}/{c+1}/{c+1}' for a, b, c in f]
    else:
        lines += [f'f {a+1}//{a+1} {b+1}//{b+1} {c+1}//{c+1}' for a, b, c in f]

    return ('\n'.join(lines) + '\n').encode('ascii')

def merge_meshes(parts: list[tuple[np.ndarray, np.ndarray]]) -> tuple[np.ndarray, np.ndarray]:
    vs, fs, off = [], [], 0

    for v, f in parts:
        vs.append(np.asarray(v, dtype = np.float64))
        fs.append(np.asarray(f, dtype = np.int32) + off)
        off += len(v)

    return np.vstack(vs), np.vstack(fs)

def tube_faces(n_rings: int, n_seg: int, caps: tuple[int, int] | None = None) -> np.ndarray:
    faces = []

    for i in range(n_rings - 1):
        b0, b1 = i * n_seg, (i + 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            faces.extend([[b0 + j, b1 + j, b1 + jn], [b0 + j, b1 + jn, b0 + jn]])

    if exists(caps):
        c0, c1 = caps
        last = (n_rings - 1) * n_seg
        for j in range(n_seg):
            jn = (j + 1) % n_seg
            faces.extend([[c0, jn, j], [c1, last + j, last + jn]])

    return np.asarray(faces, dtype = np.int32)

def ortho_frame(tangent: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    ref = np.array([1., 0., 0.]) if abs(tangent[0]) < 0.85 else np.array([0., 1., 0.])
    ex = unit(np.cross(ref, tangent))
    return ex, np.cross(tangent, ex)

def box_mesh(center, half) -> tuple[np.ndarray, np.ndarray]:
    cx, cy, cz = center
    hx, hy, hz = half
    corners = np.array([
        [cx - hx, cy - hy, cz - hz], [cx + hx, cy - hy, cz - hz],
        [cx + hx, cy + hy, cz - hz], [cx - hx, cy + hy, cz - hz],
        [cx - hx, cy - hy, cz + hz], [cx + hx, cy - hy, cz + hz],
        [cx + hx, cy + hy, cz + hz], [cx - hx, cy + hy, cz + hz],
    ], dtype = np.float64)

    quads = ((0, 3, 2, 1), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (0, 4, 7, 3), (1, 2, 6, 5))
    verts, faces = [], []

    for q in quads:
        b = len(verts)
        verts.extend(corners[i] for i in q)
        faces.extend([[b, b + 1, b + 2], [b, b + 2, b + 3]])

    return np.asarray(verts), np.asarray(faces, dtype = np.int32)

def cyl_mesh(p0, p1, r0: float, r1: float | None = None, n_seg: int = 18) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(p0, dtype = np.float64)
    b = np.asarray(p1, dtype = np.float64)
    r1 = default(r1, r0)

    ex, ey = ortho_frame(unit(b - a))
    ang = np.linspace(0., 2. * math.pi, n_seg, endpoint = False)

    verts = [c + r * (math.cos(t) * ex + math.sin(t) * ey) for c, r in ((a, r0), (b, r1)) for t in ang]
    c0, c1 = len(verts), len(verts) + 1
    verts.extend([a, b])

    return np.asarray(verts, dtype = np.float64), tube_faces(2, n_seg, caps = (c0, c1))

def swept_rail_mesh(pts: np.ndarray, rx: float, ry: float, n_ring: int = 10) -> tuple[np.ndarray, np.ndarray]:
    n_pts = len(pts)
    ang = np.linspace(0., 2. * math.pi, n_ring, endpoint = False)
    verts = []

    for i in range(n_pts):
        t = unit(pts[min(i + 1, n_pts - 1)] - pts[max(i - 1, 0)])
        ex, ey = ortho_frame(t)
        for a in ang:
            ca = math.copysign(abs(math.cos(a)) ** 0.72, math.cos(a))
            sa = math.copysign(abs(math.sin(a)) ** 0.72, math.sin(a))
            verts.append(pts[i] + (rx * ca) * ex + (ry * sa) * ey)

    c0, c1 = len(verts), len(verts) + 1
    verts.extend([pts[0], pts[-1]])
    return np.asarray(verts, dtype = np.float64), tube_faces(n_pts, n_ring, caps = (c0, c1))

def grid_slab_obj(
    xx: np.ndarray,
    yy: np.ndarray,
    z_top: np.ndarray,
    z_bot: np.ndarray,
    uvs: np.ndarray | None = None,
    cut_mask: np.ndarray | None = None,
) -> bytes:
    """Closed smooth prism between two (nx, ny) height fields, optionally omitting top faces inside `cut_mask`."""
    nx, ny = xx.shape
    top_v = np.stack([xx, yy, z_top], axis = -1).reshape(-1, 3)
    bot_v = np.stack([xx, yy, z_bot], axis = -1).reshape(-1, 3)
    verts = np.vstack([top_v, bot_v])
    uv_all = np.vstack([uvs, uvs]) if exists(uvs) else None

    off = nx * ny
    vid = lambda i, j: i * ny + j
    faces = []

    for i in range(nx - 1):
        for j in range(ny - 1):
            a, b, c, d = vid(i, j), vid(i + 1, j), vid(i + 1, j + 1), vid(i, j + 1)
            if not exists(cut_mask) or not cut_mask[i, j]:
                faces.extend([[a, b, c], [a, c, d]])
            faces.extend([[off + a, off + c, off + b], [off + a, off + d, off + c]])

    for j in range(ny - 1):
        a, b = vid(0, j), vid(0, j + 1)
        faces.extend([[off + a, a, b], [off + a, b, off + b]])
        a, b = vid(nx - 1, j), vid(nx - 1, j + 1)
        faces.extend([[off + a, b, a], [off + a, off + b, b]])

    for i in range(nx - 1):
        a, b = vid(i, 0), vid(i + 1, 0)
        faces.extend([[off + a, b, a], [off + a, off + b, b]])
        a, b = vid(i, ny - 1), vid(i + 1, ny - 1)
        faces.extend([[off + a, a, b], [off + a, b, off + b]])

    return pack_obj(verts, np.asarray(faces, dtype = np.int32), uvs = uv_all)

# surgical meshes (Ethicon CT-1 needle, braided Vicryl suture, dVRK EndoWrist, two-hole porcine lips)

def build_needle_obj(n_arc: int = 72, n_ring: int = 20) -> bytes:
    """True-gauge 0.68 mm Ethicon CT-1 1/2-circle needle (swage -> micro-ribbed oval body -> 0.025 mm point)."""
    s_vals = np.linspace(0., 1., n_arc)
    angs = np.radians((ARC_START_DEG - 4.) + s_vals * ((ARC_END_DEG + 4.) - (ARC_START_DEG - 4.)))
    pts = np.column_stack([ARC_R * np.cos(angs) - NEEDLE_CENTER[0], ARC_R * np.sin(angs) - NEEDLE_CENTER[1], np.zeros(n_arc)])

    ring_th = np.linspace(0., 2. * math.pi, n_ring, endpoint = False)
    bz = np.array([0., 0., 1.])
    verts = []

    for i, s in enumerate(s_vals):
        t = unit(pts[min(i + 1, n_arc - 1)] - pts[max(i - 1, 0)])
        nr = unit(np.cross(bz, t))

        if s < 0.12:
            neck = 1. - 0.08 * math.exp(-((s - 0.095) / 0.018) ** 2)
            rr, rz, tri_b = 0.00033 * neck, 0.00033 * neck, 0.
        elif s < 0.64:
            u = min(1., (s - 0.12) / 0.06)
            rr, rz, tri_b = 0.00033 * (1. - 0.09 * u), 0.00033 * (1. + 0.18 * u), 0.
        else:
            u = (s - 0.64) / 0.36
            taper = max(0.04, (1. - u) ** 1.18)
            rr, rz = 0.00030 * taper, 0.00039 * taper
            tri_b = 0.18 * math.sin(min(1., u * 1.4) * math.pi * 0.5)

        for a in ring_th:
            tri = 1. + tri_b * math.cos(3. * a)
            ca, sa = math.cos(a), math.sin(a)
            if 0.12 <= s < 0.64:
                ca = math.copysign(abs(ca) ** 0.78, ca) * (1. + 0.035 * math.cos(8. * a) * ca * ca)
                sa = math.copysign(abs(sa) ** 0.88, sa)
            verts.append(pts[i] + (rr * tri * ca) * nr + (rz * tri * sa) * bz)

    swage_i, tip_i = len(verts), len(verts) + 1
    verts.extend([pts[0], pts[-1] + unit(pts[-1] - pts[-2]) * 0.0014])
    return pack_obj(np.asarray(verts), tube_faces(n_arc, n_ring, caps = (swage_i, tip_i)))

def build_suture_tail_obj(n_pts: int = 28, n_ring: int = 10) -> bytes:
    """Delicate 0.34 mm braided 2-0 Vicryl suture tail swaged into the needle butt."""
    a0 = math.radians(ARC_START_DEG - 4.)
    p0 = np.array([ARC_R * math.cos(a0) - NEEDLE_CENTER[0], ARC_R * math.sin(a0) - NEEDLE_CENTER[1], 0.])
    t0 = np.array([-math.sin(a0), math.cos(a0), 0.])
    n0 = np.array([math.cos(a0), math.sin(a0), 0.])

    s = np.linspace(0., 1., n_pts)
    pts = np.array([
        p0 + t0 * (0.020 * u) + n0 * (0.0032 * math.sin(u * 2.4) - 0.0022 * u * u) + np.array([0., 0., 0.0005 * math.sin(u * 3.1)])
        for u in s
    ])

    ang = np.linspace(0., 2. * math.pi, n_ring, endpoint = False)
    verts = []

    for i, u in enumerate(s):
        t = unit(pts[min(i + 1, n_pts - 1)] - pts[max(i - 1, 0)])
        e1 = unit(np.cross(np.array([0., 0., 1.]), t))
        e2 = np.cross(t, e1)
        rb = 0.00018 * (1. - 0.12 * u)
        for a in ang:
            r = rb * (1. + 0.12 * math.sin(3. * a + u * 44.))
            verts.append(pts[i] + r * (math.cos(a) * e1 + math.sin(a) * e2))

    return pack_obj(np.asarray(verts), tube_faces(n_pts, n_ring))

def build_clevis_prox_obj() -> bytes:
    v, f = merge_meshes([
        cyl_mesh((0., 0., -0.0022), (0., 0., 0.0018), 0.0029, 0.0027),
        box_mesh((0., +0.0020, 0.0033), (0.0021, 0.00055, 0.0028)),
        box_mesh((0., -0.0020, 0.0033), (0.0021, 0.00055, 0.0028)),
        cyl_mesh((0., +0.0015, CLEVIS_LEN), (0., +0.0027, CLEVIS_LEN), 0.0019, n_seg = 16),
        cyl_mesh((0., -0.0027, CLEVIS_LEN), (0., -0.0015, CLEVIS_LEN), 0.0019, n_seg = 16),
        cyl_mesh((-0.0025, 0., 0.), (+0.0025, 0., 0.), 0.0020, n_seg = 16),
    ])
    return pack_obj(v, f)

def build_clevis_dist_obj() -> bytes:
    v, f = merge_meshes([
        cyl_mesh((0., -0.0014, 0.), (0., +0.0014, 0.), 0.0019, n_seg = 16),
        box_mesh((+0.0019, 0., 0.0012), (0.00055, 0.0018, 0.0020)),
        box_mesh((-0.0019, 0., 0.0012), (0.00055, 0.0018, 0.0020)),
        cyl_mesh((-0.0026, 0., 0.0022), (+0.0026, 0., 0.0022), 0.0015, n_seg = 16),
    ])
    return pack_obj(v, f)

def build_needle_driver_jaw_obj(sign_y: float = 1., length: float = 0.0115) -> bytes:
    z_vals = np.linspace(0.0008, length, 16)
    n_ring = 14
    angles = np.linspace(0., math.pi, n_ring, endpoint = True)
    verts, uvs = [], []

    for z in z_vals:
        s = (z - 0.0008) / max(length - 0.0008, 1e-6)
        wx = 0.00205 * (1. - 0.42 * s ** 1.35)
        hy = 0.00165 * (1. - 0.48 * s ** 1.25)

        ring, r_uv = [], []
        for j, a in enumerate(angles):
            ca, sa = -math.cos(a), math.sin(a)
            ring.append([wx * math.copysign(abs(ca) ** 0.85, ca), sign_y * (0.00018 + hy * sa ** 0.82), z])
            r_uv.append([s, j / (n_ring - 1)])

        if sign_y < 0:
            ring, r_uv = ring[::-1], r_uv[::-1]

        verts.extend(ring)
        uvs.extend(r_uv)

    c0, c1 = len(verts), len(verts) + 1
    verts.extend([[0., sign_y * 0.0009, 0.0005], [0., sign_y * 0.00038, length + 0.0007]])
    uvs.extend([[0., 0.5], [1., 0.5]])

    return pack_obj(np.asarray(verts), tube_faces(len(z_vals), n_ring, caps = (c0, c1)), uvs = np.asarray(uvs))

def build_fenestrated_jaw_obj(sign_y: float = 1., length: float = 0.0145) -> bytes:
    n_side = 12
    zs = np.linspace(0.0022, length - 0.0014, n_side)
    left = np.array([
        [-(0.00155 - 0.00038 * k / (n_side - 1)), sign_y * (0.00078 - 0.00018 * k / (n_side - 1)), z]
        for k, z in enumerate(zs)
    ])
    tip = np.array([
        [0.00117 * math.cos(a), sign_y * 0.00060, (length - 0.0014) + 0.0014 * math.sin(a)]
        for a in np.linspace(math.pi, 0., 9)[1:-1]
    ])
    right = left[::-1].copy()
    right[:, 0] = -right[:, 0]

    v, f = merge_meshes([
        cyl_mesh((0., sign_y * 0.00078, 0.0006), (0., sign_y * 0.00078, 0.0028), 0.00165, 0.00155, n_seg = 14),
        swept_rail_mesh(np.vstack([left, tip, right]), rx = 0.00046, ry = 0.00038),
    ])
    return pack_obj(v, f)

def _lip_hole_local_x(lip_side: int) -> float:
    return float((HOLE_R_POS[0] - LIP_R_POS[0]) if lip_side > 0 else (HOLE_L_POS[0] - LIP_L_POS[0]))

def build_pigskin_lip_obj(lip_side: int, nx: int = 44, ny: int = 56) -> bytes:
    """Smooth porcine wound lip with a tiny circular cutout opening right at the purple surgical dot."""
    uu, vv = np.meshgrid(np.linspace(-1., 1., nx), np.linspace(-1., 1., ny), indexing = 'ij')
    sx = np.minimum(np.clip(1. - np.abs(uu), 0., 1.) / 0.26, 1.)
    sy = np.minimum(np.clip(1. - np.abs(vv), 0., 1.) / 0.20, 1.)

    dome = (smoothstep(sx) * smoothstep(sy)) ** 0.45
    ripple = 0.00032 * np.sin(uu * 4.5 + 0.4) * np.cos(vv * 5.8 - 0.5) + 0.00018 * np.cos((uu - vv) * 8.)
    z_top = (LIP_HZ - 0.0038) + (0.0038 + ripple) * dome

    inner = np.clip((-lip_side * uu - 0.45) / 0.55, 0., 1.)
    xx = uu * LIP_HX + lip_side * 0.0016 * (1. - vv * vv) * inner
    yy = vv * LIP_HY

    hx0 = _lip_hole_local_x(lip_side)
    r_hole = np.hypot(xx - hx0, yy)
    bevel = np.exp(-((np.maximum(0., r_hole - HOLE_VIS_R) / 0.0016) ** 2))
    z_top = z_top - 0.00085 * bevel

    cx = 0.25 * (xx[:-1, :-1] + xx[1:, :-1] + xx[1:, 1:] + xx[:-1, 1:])
    cy = 0.25 * (yy[:-1, :-1] + yy[1:, :-1] + yy[1:, 1:] + yy[:-1, 1:])
    cut_mask = np.hypot(cx - hx0, cy) < (HOLE_VIS_R * 1.22)

    u_tex = (uu + 1.) * 0.5 if lip_side < 0 else (1. - uu) * 0.5
    uvs = np.stack([u_tex, (vv + 1.) * 0.5], axis = -1).reshape(-1, 2)

    return grid_slab_obj(xx, yy, z_top, np.full_like(z_top, -LIP_HZ), uvs = uvs, cut_mask = cut_mask)

def build_hole_bore_obj(lip_side: int, n_seg: int = 36) -> bytes:
    """Razor-smooth tiny circular dermal aperture + curved tunnel lining angling toward the wound cleft."""
    ang = np.linspace(0., 2. * math.pi, n_seg, endpoint = False)
    specs = (
        (0.00265, -0.00055, 0.0000),
        (0.00225, -0.00020, 0.0000),
        (0.00175, -0.00025, 0.0000),
        (0.00142, -0.00085, -lip_side * 0.0004),
        (0.00138, -0.00220, -lip_side * 0.0015),
        (0.00142, -0.00380, -lip_side * 0.0032),
        (0.00160, -0.00520, -lip_side * 0.0052),
    )

    verts = []
    for rad, dz, dx in specs:
        for a in ang:
            verts.append([dx + rad * math.cos(a), rad * math.sin(a), dz])

    faces = tube_faces(len(specs), n_seg)[:, ::-1]
    return pack_obj(np.asarray(verts, dtype = np.float64), faces)

def build_wound_bed_obj(nx: int = 12, ny: int = 24) -> bytes:
    uu, vv = np.meshgrid(np.linspace(-1., 1., nx), np.linspace(-1., 1., ny), indexing = 'ij')
    end = smoothstep(np.clip((1. - np.abs(vv)) / 0.14, 0., 1.))
    z_top = 0.0058 * (0.35 + 0.65 * end) - 0.0022 * (1. - uu * uu) * end + 0.00022 * np.sin(uu * 5.) * np.cos(vv * 9.)
    return grid_slab_obj(uu * 0.0046, vv * 0.0325, z_top, np.full_like(z_top, -0.0058))

# procedural pbr textures

def make_pigskin_png(size: int = 512) -> bytes:
    rng = np.random.default_rng(7)
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    u, v = xx, 1. - yy

    mottle = sum(
        amp * np.sin(2 * math.pi * freq * u + rng.uniform(0, 2 * math.pi)) * np.cos(2 * math.pi * freq * v + rng.uniform(0, 2 * math.pi))
        for freq, amp in ((2., 0.40), (5., 0.25), (11., 0.16), (23., 0.10))
    )
    mottle = (mottle - mottle.min()) / (mottle.max() - mottle.min() + 1e-6)

    pores = np.zeros((size, size), dtype = np.float32)
    for _ in range(420):
        px, py, rad = rng.uniform(0, size), rng.uniform(0, size), rng.uniform(1.1, 2.4)
        pores += np.exp(-(((xx * size - px) ** 2 + (yy * size - py) ** 2) / (rad * rad)))
    pores = np.clip(pores, 0., 1.)

    veins = 0.09 * np.exp(-(np.sin(2 * math.pi * (u * 3. + 0.14 * np.sin(v * 11.))) ** 2) / 0.005)
    veins += 0.06 * np.exp(-(np.sin(2 * math.pi * (v * 3.5 + 0.12 * np.cos(u * 13.))) ** 2) / 0.005)
    detail = rng.normal(0., 0.011, (size, size)).astype(np.float32) - 0.015 * np.sin(2 * math.pi * (u * 26. + v * 7.))
    margin = np.clip((u - 0.84) / 0.16, 0., 1.) ** 1.6

    r = 0.78 + 0.06 * mottle - 0.10 * pores - 0.02 * veins + detail - 0.10 * margin
    g = 0.54 + 0.05 * mottle - 0.11 * pores - 0.11 * veins + detail - 0.30 * margin
    b = 0.49 + 0.05 * mottle - 0.09 * pores - 0.09 * veins + detail - 0.26 * margin

    u_hole = 0.5 + (_lip_hole_local_x(-1) / (2. * LIP_HX))
    dx_mm = (u - u_hole) * (2. * LIP_HX * 1000.)
    dy_mm = (v - 0.50) * (2. * LIP_HY * 1000.)
    r_mm = np.hypot(dx_mm, dy_mm)
    ring = np.exp(-(((r_mm - 2.05) / 0.65) ** 2))
    rim_shadow = np.clip(1. - r_mm / 1.75, 0., 1.)

    rgb = np.stack([
        (r * (1. - 0.72 * ring) + 0.30 * 0.72 * ring) * (1. - 0.45 * rim_shadow),
        (g * (1. - 0.82 * ring) + 0.12 * 0.82 * ring) * (1. - 0.55 * rim_shadow),
        (b * (1. - 0.40 * ring) + 0.64 * 0.40 * ring) * (1. - 0.45 * rim_shadow),
    ], axis = -1)
    return png_bytes(rgb)

def make_knurled_png(size: int = 256) -> bytes:
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32) / size
    u, v = xx, 1. - yy
    brush = np.random.default_rng(19).normal(0., 0.025, (size, 1)).astype(np.float32)
    pad = np.clip(1. - np.minimum(v, 1. - v) / 0.18, 0., 1.)
    diamond = 0.5 + 0.5 * np.sin(2 * math.pi * (u * 26. + v * 14.)) * np.sin(2 * math.pi * (u * 26. - v * 14.))
    val = (0.82 + brush) * (1. - pad) + (0.34 + 0.16 * diamond) * pad
    return png_bytes(np.stack([val * 0.96, val * 0.98, val * 1.02], axis = -1))

def make_grid_png(size: int = 256) -> bytes:
    img = np.full((size, size, 3), [17, 22, 28], dtype = np.uint8)
    img[:2, :] = img[:, :2] = [42, 52, 64]
    img[size // 2 : size // 2 + 1, :] = img[:, size // 2 : size // 2 + 1] = [28, 35, 44]
    return png_bytes(img)

MESH_BUILDERS = dict(
    needle_vis = build_needle_obj,
    suture_tail = build_suture_tail_obj,
    clevis_prox = build_clevis_prox_obj,
    clevis_dist = build_clevis_dist_obj,
    jaw_nd_upper = partial(build_needle_driver_jaw_obj, +1.),
    jaw_nd_lower = partial(build_needle_driver_jaw_obj, -1.),
    jaw_fg_upper = partial(build_fenestrated_jaw_obj, +1.),
    jaw_fg_lower = partial(build_fenestrated_jaw_obj, -1.),
    lip_left = partial(build_pigskin_lip_obj, -1),
    lip_right = partial(build_pigskin_lip_obj, +1),
    hole_bore_l = partial(build_hole_bore_obj, -1),
    hole_bore_r = partial(build_hole_bore_obj, +1),
    wound_bed = build_wound_bed_obj,
)

def build_mj_assets() -> dict[str, bytes]:
    return {f'{k}.obj': fn() for k, fn in MESH_BUILDERS.items()} | {
        'pigskin.png': make_pigskin_png(),
        'knurl.png': make_knurled_png(),
        'mat.png': make_grid_png(),
    }

# dual mjcf builder (firm open-tunnel collision boxes + smooth PBR visual meshes)

def _skin_collision_boxes(hole_half: float = HOLE_COL_HALF) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float]]]:
    """Firm dermal collision slabs framing two open surgical tunnels of half-width `hole_half`."""
    sx, sy = float(SKIN_CENTER[0]), float(SKIN_CENTER[1])
    hx, hy = float(SKIN_HALF[0]), float(SKIN_HALF[1])
    x_min, x_max = sx - hx, sx + hx
    y_min, y_max = sy - hy, sy + hy

    hw = float(hole_half)
    z_floor = TUNNEL_FLOOR_Z
    z_br = BRIDGE_BOT_Z
    z_top = SKIN_TOP

    def slab(name: str, x0: float, x1: float, y0: float, y1: float, z0: float, z1: float):
        return (name, (0.5 * (x0 + x1), 0.5 * (y0 + y1), 0.5 * (z0 + z1)), (0.5 * (x1 - x0), 0.5 * (y1 - y0), 0.5 * (z1 - z0)))

    hr_x, hl_x = float(HOLE_R_POS[0]), float(HOLE_L_POS[0])
    cleft_half = 0.0016

    return [
        slab('skin_base',     x_min, x_max, y_min, y_max, 0.0, z_floor),
        slab('skin_front',    x_min, x_max, y_min, sy - hw, z_floor, z_top),
        slab('skin_back',     x_min, x_max, sy + hw, y_max, z_floor, z_top),
        slab('skin_outer_r',  hr_x + hw, x_max, sy - hw, sy + hw, z_floor, z_top),
        slab('skin_outer_l',  x_min, hl_x - hw, sy - hw, sy + hw, z_floor, z_top),
        slab('skin_bridge_r', sx + cleft_half, hr_x - hw, sy - hw, sy + hw, z_br, z_top),
        slab('skin_bridge_l', hl_x + hw, sx - cleft_half, sy - hw, sy + hw, z_br, z_top),
    ]

def _arm_xml(p: str, rcm: np.ndarray, collar_mat: str, visual: bool, *, is_left: bool) -> str:
    rx, ry, rz = rcm

    if visual:
        shaft = f"""
            <geom name="{p}_trocar" type="cylinder" fromto="0 0 -0.22 0 0 -0.145" size="0.0052" material="dark_metal" contype="0" conaffinity="0"/>
            <geom name="{p}_shaft" type="cylinder" fromto="0 0 -0.20 0 0 -0.025" size="0.0031" material="dvrk_shaft" contype="0" conaffinity="0"/>
            <geom name="{p}_ring_p" type="cylinder" fromto="0 0 -0.0265 0 0 -0.0242" size="0.0036" material="chrome" contype="0" conaffinity="0"/>
            <geom name="{p}_collar" type="cylinder" fromto="0 0 -0.0242 0 0 -0.0068" size="0.0035" material="{collar_mat}" contype="0" conaffinity="0"/>
            <geom name="{p}_ring_d" type="cylinder" fromto="0 0 -0.0068 0 0 -0.0046" size="0.0034" material="chrome" contype="0" conaffinity="0"/>
            <geom name="{p}_neck" type="cylinder" fromto="0 0 -0.0046 0 0 -0.0012" size="0.0029" material="dark_metal" contype="0" conaffinity="0"/>
            <camera name="wrist_{p}" pos="0 0.015 -0.036" xyaxes="-1 0 0 0 0.87 0.49" fovy="54"/>"""
        prox = f"""
              <geom name="{p}_clevis_p" type="mesh" mesh="clevis_prox" material="chrome" contype="0" conaffinity="0"/>
              <geom name="{p}_pin_p" type="cylinder" fromto="-0.0032 0 0 0.0032 0 0" size="0.00085" material="dark_metal" contype="0" conaffinity="0"/>"""
        dist = f"""
                <geom name="{p}_clevis_d" type="mesh" mesh="clevis_dist" material="chrome" contype="0" conaffinity="0"/>
                <geom name="{p}_pin_y" type="cylinder" fromto="0 -0.0029 0 0 0.0029 0" size="0.00075" material="dark_metal" contype="0" conaffinity="0"/>
                <geom name="{p}_pin_j" type="cylinder" fromto="-0.0028 0 0.0022 0.0028 0 0.0022" size="0.00070" material="dark_metal" contype="0" conaffinity="0"/>"""
        mesh_a, mesh_b, jmat = ('jaw_fg_upper', 'jaw_fg_lower', 'chrome') if is_left else ('jaw_nd_upper', 'jaw_nd_lower', 'mat_jaw_nd')
        ja_vis = f'<geom name="{p}_jawa_vis" type="mesh" mesh="{mesh_a}" material="{jmat}" contype="0" conaffinity="0"/>'
        jb_vis = f'<geom name="{p}_jawb_vis" type="mesh" mesh="{mesh_b}" material="{jmat}" contype="0" conaffinity="0"/>'
    else:
        shaft = f'<geom name="{p}_shaft" type="capsule" fromto="0 0 -0.18 0 0 -0.008" size="0.0035" contype="0" conaffinity="0" rgba="0.5 0.5 0.55 1"/>'
        prox = dist = ja_vis = jb_vis = ''

    return f"""
    <body name="{p}_rcm" quat="0 1 0 0" pos="{rx:.4f} {ry:.4f} {rz:.4f}">
      <inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
      <joint name="{p}_yaw" type="hinge" axis="0 1 0" range="-1.35 1.35" damping="0.22" armature="0.002"/>
      <joint name="{p}_pitch" type="hinge" axis="1 0 0" range="-1.35 1.35" damping="0.22" armature="0.002"/>
      <body name="{p}_cannula" pos="0 0 0">
        <inertial pos="0 0 -0.04" mass="0.05" diaginertia="2e-5 2e-5 2e-5"/>
        <joint name="{p}_insert" type="slide" axis="0 0 1" range="0.06 0.29" damping="3.5" armature="0.004"/>
        <joint name="{p}_roll" type="hinge" axis="0 0 1" range="-3.14 3.14" damping="0.07" armature="0.0008"/>{shaft}
        <body name="{p}_wrist_p" pos="0 0 0">
          <inertial pos="0 0 0.0025" mass="0.010" diaginertia="1.5e-6 1.5e-6 1.5e-6"/>
          <joint name="{p}_wpitch" type="hinge" axis="1 0 0" range="-1.45 1.45" damping="0.06" armature="0.0006"/>{prox}
          <body name="{p}_wrist" pos="0 0 {CLEVIS_LEN:.5f}">
            <inertial pos="0 0 0.001" mass="0.008" diaginertia="1.2e-6 1.2e-6 1.2e-6"/>
            <joint name="{p}_wyaw" type="hinge" axis="0 1 0" range="-1.45 1.45" damping="0.06" armature="0.0006"/>{dist}
            <body name="{p}_jaw_a" pos="0 0 0">
              <inertial pos="0 0.0015 0.006" mass="0.006" diaginertia="4e-7 4e-7 4e-7"/>
              <joint name="{p}_jawa" type="hinge" axis="-1 0 0" range="-0.03 0.58" damping="0.06" armature="0.0008"/>
              <geom name="{p}_jaw_a_l" type="capsule" fromto="-0.0018 0.0018 0.0025 -0.0018 0.0018 0.0110" size="0.0011" contype="0" conaffinity="0" rgba="0.82 0.85 0.90 0"/>
              <geom name="{p}_jaw_a_r" type="capsule" fromto="0.0018 0.0018 0.0025 0.0018 0.0018 0.0110" size="0.0011" contype="0" conaffinity="0" rgba="0.82 0.85 0.90 0"/>{ja_vis}
            </body>
            <body name="{p}_jaw_b" pos="0 0 0">
              <inertial pos="0 -0.0015 0.006" mass="0.006" diaginertia="4e-7 4e-7 4e-7"/>
              <joint name="{p}_jawb" type="hinge" axis="1 0 0" range="-0.03 0.58" damping="0.06" armature="0.0008"/>
              <geom name="{p}_jaw_b_l" type="capsule" fromto="-0.0018 -0.0018 0.0025 -0.0018 -0.0018 0.0110" size="0.0011" contype="0" conaffinity="0" rgba="0.82 0.85 0.90 0"/>
              <geom name="{p}_jaw_b_r" type="capsule" fromto="0.0018 -0.0018 0.0025 0.0018 -0.0018 0.0110" size="0.0011" contype="0" conaffinity="0" rgba="0.82 0.85 0.90 0"/>{jb_vis}
            </body>
          </body>
        </body>
      </body>
    </body>"""

def _arm_actuators_xml(p: str) -> str:
    # Crisp surgical servo gains (cuts arm gravity sag from ~2.0 mm down to ~0.4 mm)
    return f"""
    <position name="act_{p}_yaw" joint="{p}_yaw" kp="65" kv="0" forcerange="-8.0 8.0" ctrlrange="-1.35 1.35"/>
    <position name="act_{p}_pitch" joint="{p}_pitch" kp="65" kv="0" forcerange="-8.0 8.0" ctrlrange="-1.35 1.35"/>
    <position name="act_{p}_ins" joint="{p}_insert" kp="520" kv="0" forcerange="-35 35" ctrlrange="0.06 0.29"/>
    <position name="act_{p}_roll" joint="{p}_roll" kp="14.0" kv="0" forcerange="-3.5 3.5" ctrlrange="-3.14 3.14"/>
    <position name="act_{p}_wp" joint="{p}_wpitch" kp="14.0" kv="0" forcerange="-3.2 3.2" ctrlrange="-1.45 1.45"/>
    <position name="act_{p}_wy" joint="{p}_wyaw" kp="14.0" kv="0" forcerange="-3.2 3.2" ctrlrange="-1.45 1.45"/>
    <position name="act_{p}_ja" joint="{p}_jawa" kp="7.5" kv="0" forcerange="-1.6 1.6" ctrlrange="-0.09 0.55"/>
    <position name="act_{p}_jb" joint="{p}_jawb" kp="7.5" kv="0" forcerange="-1.6 1.6" ctrlrange="-0.09 0.55"/>"""

def build_suture_xml(visual: bool = False, hole_half: float = HOLE_COL_HALF) -> str:
    jaw_cols = tuple(f'{p}_jaw_{ab}_{lr}' for p in ('l', 'r') for ab in ('a', 'b') for lr in ('l', 'r'))
    l_jaws = tuple(j for j in jaw_cols if j.startswith('l_'))
    r_jaws = tuple(j for j in jaw_cols if j.startswith('r_'))
    skin_boxes = _skin_collision_boxes(hole_half = hole_half)
    skin_names = tuple(name for name, _, _ in skin_boxes)

    needle_geoms, pairs = [], []

    for i in range(len(NEEDLE_PTS) - 1):
        p0, p1 = NEEDLE_PTS[i], NEEDLE_PTS[i + 1]
        name = f'needle_seg_{i}'
        alpha = 0 if visual else 1

        # Clean uniform true-scale 0.65 mm skin/table collision radius (fits cleanly through 2.4 mm holes)
        needle_geoms.append(f'<geom name="{name}" type="capsule" fromto="{p0[0]:.5f} {p0[1]:.5f} 0 {p1[0]:.5f} {p1[1]:.5f} 0" size="{NEEDLE_SKIN_R:.5f}" density="7800" contype="0" conaffinity="0" rgba="0.85 0.88 0.92 {alpha}"/>')
        pairs.append(f'<pair geom1="table" geom2="{name}" condim="3" friction="0.6 0.6 0.005 0.001 0.001" solref="0.008 1.0"/>')
        pairs.extend(f'<pair geom1="{sn}" geom2="{name}" condim="3" friction="0.22 0.22 0.005 0.001 0.001" solref="0.008 1.0" solimp="0.95 0.99 0.0005"/>' for sn in skin_names)

        # Jaw-only concentric grip sleeve + two-point vise anti-roll ribs (strictly zero skin/table collision)
        grip = f'needle_grip_{i}'
        needle_geoms.append(f'<geom name="{grip}" type="capsule" fromto="{p0[0]:.5f} {p0[1]:.5f} 0 {p1[0]:.5f} {p1[1]:.5f} 0" size="{NEEDLE_GRIP_R:.5f}" density="50" contype="0" conaffinity="0" rgba="0.85 0.88 0.92 0"/>')
        pairs.extend(f'<pair geom1="{jn}" geom2="{grip}" condim="3" friction="2.8 2.8 0.03 0.008 0.008" solref="0.006 1.0" solimp="0.95 0.99 0.0005"/>' for jn in jaw_cols)

        if i in (0, 1, 2):
            rib_r = f'needle_rib_r_{i}'
            needle_geoms.append(f'<geom name="{rib_r}" type="capsule" fromto="{p0[0]:.5f} {p0[1]:.5f} 0.0020 {p1[0]:.5f} {p1[1]:.5f} 0.0020" size="0.00102" density="50" contype="0" conaffinity="0" rgba="0.85 0.88 0.92 0"/>')
            pairs.extend(f'<pair geom1="{jn}" geom2="{rib_r}" condim="3" friction="2.8 2.8 0.03 0.008 0.008" solref="0.006 1.0" solimp="0.95 0.99 0.0005"/>' for jn in r_jaws)

        if i in (5, 6):
            rib_l = f'needle_rib_l_{i}'
            n_dir = unit(0.5 * (p0 + p1) + NEEDLE_CENTER)
            off = np.array([n_dir[0] * 0.0010, n_dir[1] * 0.0010, 0.0018])
            needle_geoms.append(f'<geom name="{rib_l}" type="capsule" fromto="{p0[0] + off[0]:.5f} {p0[1] + off[1]:.5f} {off[2]:.5f} {p1[0] + off[0]:.5f} {p1[1] + off[1]:.5f} {off[2]:.5f}" size="0.00102" density="50" contype="0" conaffinity="0" rgba="0.85 0.88 0.92 0"/>')
            pairs.extend(f'<pair geom1="{jn}" geom2="{rib_l}" condim="3" friction="2.8 2.8 0.03 0.008 0.008" solref="0.006 1.0" solimp="0.95 0.99 0.0005"/>' for jn in l_jaws)

    # Both left and right jaws physically collide with table and dermal tissue (no arm ghosting through skin)
    upper_skin = ('skin_front', 'skin_back', 'skin_outer_r', 'skin_outer_l', 'skin_bridge_r', 'skin_bridge_l')
    for jn in jaw_cols:
        pairs.append(f'<pair geom1="table" geom2="{jn}" condim="3" friction="0.6 0.6 0.005 0.001 0.001" solref="0.008 1.0"/>')
        pairs.extend(f'<pair geom1="{sn}" geom2="{jn}" condim="3" friction="0.6 0.6 0.005 0.001 0.001" solref="0.012 1.0"/>' for sn in upper_skin)

    sx, sy = float(SKIN_CENTER[0]), float(SKIN_CENTER[1])
    hx, hy = float(SKIN_HALF[0]), float(SKIN_HALF[1])

    col_rgba = '0 0 0 0' if visual else '0.82 0.58 0.53 1'
    col_xml = '\n    '.join(
        f'<geom name="{n}" type="box" pos="{p[0]:.5f} {p[1]:.5f} {p[2]:.5f}" size="{s[0]:.5f} {s[1]:.5f} {s[2]:.5f}" rgba="{col_rgba}" contype="0" conaffinity="0"/>'
        for n, p, s in skin_boxes
    )

    if visual:
        needle_geoms += [
            '<geom name="needle_mesh" type="mesh" mesh="needle_vis" material="needle_steel" contype="0" conaffinity="0"/>',
            '<geom name="suture_mesh" type="mesh" mesh="suture_tail" material="suture_thread" contype="0" conaffinity="0"/>',
        ]
        mesh_tags = '\n    '.join(f'<mesh name="{k}" file="{k}.obj"/>' for k in MESH_BUILDERS)
        assets_xml = f"""
  <visual>
    <global offwidth="768" offheight="576" fovy="40"/>
    <quality shadowsize="2048" offsamples="4"/>
    <headlight ambient="0.14 0.14 0.16" diffuse="0.28 0.27 0.26" specular="0.22 0.22 0.22"/>
    <map fogstart="0.35" fogend="0.95"/>
    <rgba fog="0.03 0.04 0.05 1" haze="0.03 0.04 0.05 1"/>
  </visual>
  <asset>
    <texture name="tex_pigskin" type="2d" file="pigskin.png"/>
    <texture name="tex_knurl" type="2d" file="knurl.png"/>
    <texture name="tex_mat" type="2d" file="mat.png"/>
    <material name="mat_table" texture="tex_mat" texrepeat="12 12" specular="0.12" shininess="0.20" reflectance="0.03"/>
    <material name="mat_pigskin" texture="tex_pigskin" texrepeat="1 1" specular="0.24" shininess="0.30"/>
    <material name="mat_jaw_nd" texture="tex_knurl" texrepeat="1 1" specular="0.88" shininess="0.85" reflectance="0.16"/>
    <material name="mat_dermis" rgba="0.56 0.14 0.17 1" specular="0.55" shininess="0.60"/>
    <material name="mat_hole_bore" rgba="0.26 0.07 0.12 1" specular="0.45" shininess="0.55"/>
    <material name="mat_fat" rgba="0.82 0.69 0.40 1" specular="0.25" shininess="0.25"/>
    <material name="mat_tray" rgba="0.14 0.17 0.21 1" specular="0.35" shininess="0.40"/>
    <material name="dvrk_shaft" rgba="0.36 0.39 0.44 1" specular="0.65" shininess="0.58"/>
    <material name="collar_left" rgba="0.16 0.52 0.84 1" specular="0.42" shininess="0.42"/>
    <material name="collar_right" rgba="0.88 0.43 0.15 1" specular="0.42" shininess="0.42"/>
    <material name="chrome" rgba="0.84 0.87 0.91 1" specular="0.92" shininess="0.90" reflectance="0.22"/>
    <material name="dark_metal" rgba="0.20 0.23 0.27 1" specular="0.58" shininess="0.52"/>
    <material name="needle_steel" rgba="0.93 0.96 1.00 1" specular="1.0" shininess="1.0" reflectance="0.38"/>
    <material name="suture_thread" rgba="0.22 0.34 0.78 1" specular="0.38" shininess="0.42"/>
    {mesh_tags}
  </asset>"""
        skin_xml = f"""
    <geom name="table" type="plane" size="0.45 0.45 0.01" pos="0 0 0" material="mat_table" contype="0" conaffinity="0"/>
    {col_xml}
    <geom name="tray_base" type="box" pos="{sx} {sy} 0.0012" size="{hx + 0.004} {hy + 0.004} 0.0012" material="mat_tray" contype="0" conaffinity="0"/>
    <geom name="subcut_fat" type="box" pos="{sx} {sy} 0.0052" size="{hx - 0.0015} {hy - 0.0015} 0.0034" material="mat_fat" contype="0" conaffinity="0"/>
    <geom name="wound_bed_g" type="mesh" mesh="wound_bed" pos="{sx} {sy} 0.0084" material="mat_dermis" contype="0" conaffinity="0"/>
    <geom name="pigskin_lip_l" type="mesh" mesh="lip_left" pos="{LIP_L_POS[0]:.5f} {LIP_L_POS[1]:.5f} {LIP_L_POS[2]:.5f}" material="mat_pigskin" contype="0" conaffinity="0"/>
    <geom name="pigskin_lip_r" type="mesh" mesh="lip_right" pos="{LIP_R_POS[0]:.5f} {LIP_R_POS[1]:.5f} {LIP_R_POS[2]:.5f}" material="mat_pigskin" contype="0" conaffinity="0"/>
    <geom name="hole_bore_l_g" type="mesh" mesh="hole_bore_l" pos="{HOLE_L_POS[0]:.5f} {HOLE_L_POS[1]:.5f} {SKIN_TOP - 0.0003:.5f}" material="mat_hole_bore" contype="0" conaffinity="0"/>
    <geom name="hole_bore_r_g" type="mesh" mesh="hole_bore_r" pos="{HOLE_R_POS[0]:.5f} {HOLE_R_POS[1]:.5f} {SKIN_TOP - 0.0003:.5f}" material="mat_hole_bore" contype="0" conaffinity="0"/>"""
    else:
        assets_xml = ''
        skin_xml = f"""
    <geom name="table" type="plane" size="0.45 0.45 0.01" pos="0 0 0" contype="0" conaffinity="0" rgba="0.10 0.13 0.17 1"/>
    {col_xml}"""

    return f"""<mujoco model="srt_h_bimanual_dvrk_two_hole_suture">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.004" integrator="Euler" cone="pyramidal" solver="Newton" iterations="25" ls_iterations="15" tolerance="1e-6" gravity="0 0 -9.81"/>{assets_xml}
  <worldbody>
    <light name="key" pos="0.0 -0.10 0.26" dir="0 0.35 -1" diffuse="0.54 0.52 0.49" specular="0.48 0.48 0.48" castshadow="true"/>
    <light name="fill_l" pos="-0.15 0.08 0.16" dir="0.7 -0.35 -0.7" diffuse="0.22 0.24 0.28" specular="0.18 0.18 0.18" castshadow="false"/>
    <light name="fill_r" pos="0.15 0.08 0.16" dir="-0.7 -0.35 -0.7" diffuse="0.20 0.19 0.18" specular="0.18 0.18 0.18" castshadow="false"/>
    <camera name="endo_left" pos="0.002 -0.130 0.098" xyaxes="1 0 0 0 0.58 0.81" fovy="40"/>
    <camera name="closeup" pos="-0.018 -0.062 0.056" xyaxes="1 0 0 0 0.56 0.83" fovy="36"/>{skin_xml}
    {_arm_xml('l', RCM_LEFT, 'collar_left', visual, is_left = True)}
    {_arm_xml('r', RCM_RIGHT, 'collar_right', visual, is_left = False)}
    <body name="needle" pos="0.041 0.002 0.0009">
      <freejoint name="needle_free"/>
      {' '.join(needle_geoms)}
    </body>
  </worldbody>
  <contact>{' '.join(pairs)}</contact>
  <actuator>{_arm_actuators_xml('l')}{_arm_actuators_xml('r')}</actuator>
</mujoco>"""
