from __future__ import annotations

import numpy as np
import torch
from PIL import Image, ImageDraw
from torch import Tensor

def build_orthogonal_command_embeds(n_commands: int, dim: int = 64, seed: int = 42) -> Tensor:
    gen = torch.Generator().manual_seed(seed)
    q, _ = torch.linalg.qr(torch.randn((dim, n_commands), generator = gen), mode = 'reduced')
    return q.T.contiguous()

def save_video(frames: list[np.ndarray], path: str, fps: int = 24):
    import imageio.v2 as imageio
    imageio.mimsave(path, frames, fps = fps, codec = 'libx264', quality = 8, macro_block_size = 8)

def save_storyboard(frames: list[np.ndarray], captions: list[str], path: str, cols: int = 3):
    if not frames:
        return
    rows = int(np.ceil(len(frames) / cols))
    h, w, _ = frames[0].shape
    pad, cap_h = 8, 26
    canvas = np.full((rows * (h + cap_h + pad) + pad, cols * (w + pad) + pad, 3), 245, dtype = np.uint8)

    for idx, (fr, cap) in enumerate(zip(frames, captions)):
        r, c = divmod(idx, cols)
        y0, x0 = pad + r * (h + cap_h + pad), pad + c * (w + pad)
        canvas[y0:y0 + h, x0:x0 + w] = fr
        img = Image.fromarray(canvas[y0 + h:y0 + h + cap_h, x0:x0 + w])
        ImageDraw.Draw(img).text((8, 5), cap, fill = (25, 30, 45))
        canvas[y0 + h:y0 + h + cap_h, x0:x0 + w] = np.asarray(img)

    Image.fromarray(canvas).save(path)
