"""Deterministic classifier preprocessing and inverse letterbox mapping."""
from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageOps

@dataclass(frozen=True)
class Letterbox:
    left: int
    top: int
    width: int
    height: int
    original_size: tuple[int, int]

    def restore(self, heatmap: np.ndarray) -> np.ndarray:
        crop = heatmap[self.top:self.top + self.height, self.left:self.left + self.width]
        return np.asarray(Image.fromarray(crop.astype(np.float32)).resize(
            self.original_size, Image.Resampling.BILINEAR), dtype=np.float32)


def to_gray_u8(im: Image.Image) -> Image.Image:
    if im.mode in ("I;16", "I;16L", "I;16B"):
        return Image.fromarray((np.asarray(im, dtype=np.uint16) >> 8).astype(np.uint8))
    if im.mode in ("I", "F"):
        return Image.fromarray(np.clip(np.asarray(im, dtype=np.float32), 0, 255).astype(np.uint8))
    return im.convert("L")


def prepare(image: Image.Image, meta: dict):
    """Use actual checkpoint metadata; return tensor, original display, mapping."""
    import torch

    h, w = meta["img_size"]
    gray = to_gray_u8(image)
    ow, oh = gray.size
    scale = min(w / ow, h / oh)
    nw, nh = max(1, round(ow * scale)), max(1, round(oh * scale))
    resized = gray.resize((nw, nh), Image.Resampling.LANCZOS) if gray.size != (nw, nh) else gray
    if meta["autocontrast"] is not None:
        resized = ImageOps.autocontrast(resized, cutoff=meta["autocontrast"])
    left, top = (w - nw) // 2, (h - nh) // 2
    canvas = Image.new("L", (w, h), meta["letterbox_fill"])
    canvas.paste(resized, (left, top))
    x = torch.from_numpy(np.asarray(canvas, dtype=np.float32) / 255).repeat(3, 1, 1)
    mean = torch.tensor(meta["mean"], dtype=torch.float32)[:, None, None]
    std = torch.tensor(meta["std"], dtype=torch.float32)[:, None, None]
    return ((x - mean) / std)[None], gray, Letterbox(left, top, nw, nh, gray.size)
