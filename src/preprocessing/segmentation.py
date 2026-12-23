"""Notebook grayscale scaling; explicit resize for non-native input sizes."""
import numpy as np
from PIL import Image

from ..config import SIZE


def prepare(image: Image.Image):
    import torch

    gray = image.convert("L")
    resized = gray.resize((SIZE[1], SIZE[0]), Image.Resampling.BILINEAR)
    x = np.asarray(resized, dtype=np.float32) / 255.0
    return torch.from_numpy(x)[None, None], gray


def restore(array: np.ndarray, size: tuple[int, int], binary: bool = False) -> np.ndarray:
    im = Image.fromarray(array.astype(np.uint8 if binary else np.float32))
    method = Image.Resampling.NEAREST if binary else Image.Resampling.BILINEAR
    return np.asarray(im.resize(size, method))
