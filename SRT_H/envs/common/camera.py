"""Shared pinhole camera, painter rasterizer, HUD, and 2x2 quad helpers."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw


@dataclass
class CameraSpec:
    eye: np.ndarray
    target: np.ndarray
    up: np.ndarray | None = None
    fov_deg: float = 42.0
    width: int = 384
    height: int = 288
    name: str = 'endoscope'

    def __post_init__(self):
        self.eye = np.asarray(self.eye, dtype = np.float64)
        self.target = np.asarray(self.target, dtype = np.float64)
        self.up = np.array([0.0, 0.0, 1.0], dtype = np.float64) if self.up is None else np.asarray(self.up, dtype = np.float64)


def camera_basis(cam: CameraSpec):
    fwd = cam.target - cam.eye
    fwd /= max(np.linalg.norm(fwd), 1e-9)
    right = np.cross(fwd, cam.up)
    rn = np.linalg.norm(right)
    if rn < 1e-6:
        right = np.cross(fwd, np.array([0.0, 1.0, 0.0]))
        rn = np.linalg.norm(right)
    right /= max(rn, 1e-9)
    return right, np.cross(right, fwd), fwd


def project_points(pts: np.ndarray, cam: CameraSpec):
    right, up, fwd = camera_basis(cam)
    rel = pts - cam.eye[None, :]
    x_c, y_c, z_c = rel @ right, rel @ up, rel @ fwd
    f = 0.5 * cam.height / np.tan(np.deg2rad(cam.fov_deg) * 0.5)
    z_safe = np.maximum(z_c, 1e-4)
    u = cam.width * 0.5 + f * (x_c / z_safe)
    v = cam.height * 0.5 - f * (y_c / z_safe)
    return u, v, z_c, f


_L1 = np.array([0.25, -0.78, 0.58]) / np.linalg.norm([0.25, -0.78, 0.58])
_L2 = np.array([-0.55, -0.45, 0.70]) / np.linalg.norm([-0.55, -0.45, 0.70])


def rgb_tuple(c) -> tuple[int, int, int]:
    return (int(np.clip(c[0], 0, 255)), int(np.clip(c[1], 0, 255)), int(np.clip(c[2], 0, 255)))


def lerp_rgb(a: tuple[int, int, int], b: tuple[int, int, int], t: float) -> tuple[int, int, int]:
    t = float(np.clip(t, 0.0, 1.0))
    return (
        int(round(a[0] * (1.0 - t) + b[0] * t)),
        int(round(a[1] * (1.0 - t) + b[1] * t)),
        int(round(a[2] * (1.0 - t) + b[2] * t)),
    )


def shade_lambert(base: tuple[int, int, int], normal: np.ndarray, view_dir: np.ndarray, spec_pow: float, spec_gain: float) -> tuple[int, int, int]:
    diff = 0.28 + 0.56 * max(0.0, float(np.dot(normal, _L1))) + 0.20 * max(0.0, float(np.dot(normal, _L2)))
    h = _L1 + view_dir
    hn = np.linalg.norm(h)
    spec = spec_gain * (max(0.0, float(np.dot(normal, h / hn))) ** spec_pow) if hn > 1e-9 else 0.0
    return rgb_tuple((base[0] * diff + 255.0 * spec, base[1] * diff + 255.0 * spec, base[2] * diff + 255.0 * spec))


def ortho_basis(axis: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    ax = axis / max(float(np.linalg.norm(axis)), 1e-9)
    ref = np.array([0.0, 1.0, 0.0]) if abs(ax[1]) < 0.9 else np.array([1.0, 0.0, 0.0])
    u = np.cross(ax, ref)
    u /= max(float(np.linalg.norm(u)), 1e-9)
    return ax, u, np.cross(ax, u)


def add_instrument_primitives(
    items: list[tuple[float, str, tuple]],
    d: dict,
    cam: CameraSpec,
    focal: float,
    collar_col: tuple[int, int, int],
    jaw_col: tuple[int, int, int],
    quat_rotate_fn,
    jaw_state: dict | None = None,
):
    pos, quat, tip, back, jaw = d['pos'], d['quat'], d['tip'], d['back'], d['jaw']
    collar = pos - quat_rotate_fn(quat, np.array([0.0, 0.0, 0.014]))
    if jaw_state is not None and 'u_tip' in jaw_state:
        u_base, u_tip, l_base, l_tip, jaw_rad = jaw_state['u_base'], jaw_state['u_tip'], jaw_state['l_base'], jaw_state['l_tip'], 0.0020
    else:
        spread = (0.0008 + 0.0042 * jaw) * quat_rotate_fn(quat, np.array([0.0, 1.0, 0.0]))
        u_base, u_tip, l_base, l_tip, jaw_rad = pos, tip + spread, pos, tip - spread, 0.0022

    ui, vi, zi, _ = project_points(np.vstack([back, collar, pos, u_tip, l_tip, u_base, l_base]), cam)
    pt = lambda k: (float(ui[k]), float(vi[k]))
    segs = (
        (0, 1, 0.0044, (52, 58, 68), (146, 156, 170), 0.0),
        (1, 2, 0.0048, (40, 46, 56), collar_col, 0.0),
        (5, 3, jaw_rad, (64, 70, 82), jaw_col, -0.0003),
        (6, 4, jaw_rad, (64, 70, 82), jaw_col, -0.0003),
    )

    for a, b, rad, c_dk, c_hi, z_off in segs:
        zc = 0.5 * float(zi[a] + zi[b])
        if zc > 0.004:
            items.append((zc + z_off, 'tube', (pt(a), pt(b), c_dk, c_hi, max(2, int(round(rad * focal / zc))))))
    return ui, vi, zi


def vignette_backdrop(w: int, h: int, rgb: tuple[float, float, float], scale: float = 0.6) -> Image.Image:
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    r2 = ((xx - 0.5 * w) / (scale * w)) ** 2 + ((yy - 0.5 * h) / (scale * h)) ** 2
    glow = np.clip(1.0 - 0.55 * np.sqrt(r2), 0.25, 1.0)
    bg = np.stack([rgb[0] * glow, rgb[1] * glow, rgb[2] * glow], axis = -1).astype(np.uint8)
    return Image.fromarray(bg, mode = 'RGB')


def rasterize_primitives(draw: ImageDraw.ImageDraw, items: list[tuple[float, str, tuple]]):
    """Painter's-algorithm draw (largest depth first) for poly/line/tube/seg/dot."""
    items.sort(key = lambda x: x[0], reverse = True)
    for _z, kind, p in items:
        if kind == 'poly':
            draw.polygon(p[0], fill = p[1], outline = p[2])
        elif kind == 'line':
            draw.line([p[0], p[1]], fill = p[2], width = p[3])
        elif kind == 'tube':
            p0, p1, c_dark, c_hi, w = p
            draw.line([p0, p1], fill = c_dark, width = w + 2)
            draw.line([p0, p1], fill = c_hi, width = max(1, w))
            r = max(1, w // 2)
            draw.ellipse([p0[0] - r, p0[1] - r, p0[0] + r, p0[1] + r], fill = c_hi)
            draw.ellipse([p1[0] - r, p1[1] - r, p1[0] + r, p1[1] + r], fill = c_hi)
        elif kind == 'seg':
            p0, p1, w, col, hi = p
            draw.line([p0, p1], fill = (10, 12, 18), width = w + 2)
            draw.line([p0, p1], fill = col, width = w)
            if w >= 4:
                draw.line([p0, p1], fill = hi, width = max(1, w // 3))
        elif kind == 'dot':
            cx, cy, r, col = p[:4]
            outline = p[4] if len(p) > 4 else None
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill = col, outline = outline)


def draw_hud(img: Image.Image, lines: list[str], *, compact: bool = False) -> Image.Image:
    w, h = img.size
    overlay = Image.new('RGBA', (w, h), (0, 0, 0, 0))
    odraw = ImageDraw.Draw(overlay)
    if compact:
        odraw.rectangle([4, 4, min(w - 4, 178), 22], fill = (10, 14, 24, 165), outline = (66, 86, 118, 180))
        odraw.text((10, 8), lines[0], fill = (224, 236, 252, 255))
    else:
        box_h = 15 * len(lines) + 8
        odraw.rectangle([4, 4, w - 4, 4 + box_h], fill = (10, 14, 24, 178), outline = (72, 102, 145, 200))
        for k, line in enumerate(lines):
            odraw.text((10, 8 + 15 * k), line, fill = (235, 244, 255, 255))
    return Image.alpha_composite(img.convert('RGBA'), overlay).convert('RGB')


def compose_quad(p00: np.ndarray, p01: np.ndarray, p10: np.ndarray, p11: np.ndarray, divider: bool = True) -> np.ndarray:
    quad = np.concatenate([np.concatenate([p00, p01], axis = 1), np.concatenate([p10, p11], axis = 1)], axis = 0)
    if divider:
        h, w = p00.shape[:2]
        quad[h - 1:h + 1, :, :] = (48, 62, 84)
        quad[:, w - 1:w + 1, :] = (48, 62, 84)
    return quad
