"""Visualization helpers for Grad-CAM heatmaps."""

from __future__ import annotations

from pathlib import Path
from typing import Union

import numpy as np
from PIL import Image
import matplotlib.pyplot as plt

from .grad_cam import GradCAMResult


def _to_rgb_uint8(image: Union[np.ndarray, Image.Image]) -> np.ndarray:
    """Convert a grayscale/RGB image to an RGB uint8 array."""
    if isinstance(image, Image.Image):
        array = np.asarray(image.convert("RGB"))
    else:
        array = np.asarray(image)

    if array.ndim == 2:
        array = np.repeat(array[..., None], 3, axis=2)
    elif array.ndim == 3 and array.shape[0] in (1, 3) and array.shape[-1] not in (1, 3):
        # Convert channel-first images to channel-last.
        array = np.transpose(array, (1, 2, 0))

    if array.ndim != 3 or array.shape[2] not in (1, 3, 4):
        raise ValueError("image must be grayscale (H,W) or channel-last/channel-first RGB(A)")
    if array.shape[2] == 1:
        array = np.repeat(array, 3, axis=2)
    if array.shape[2] == 4:
        array = array[..., :3]

    if np.issubdtype(array.dtype, np.floating):
        array = np.nan_to_num(array, nan=0.0, posinf=1.0, neginf=0.0)
        # Float images in this project are normally in [0,1]. If values fall
        # outside that range, min-max scaling is used for display only.
        if array.min() < 0.0 or array.max() > 1.0:
            lo, hi = float(array.min()), float(array.max())
            array = (array - lo) / max(hi - lo, 1e-12)
        array = np.clip(array * 255.0, 0, 255)
    elif array.dtype != np.uint8:
        lo, hi = float(array.min()), float(array.max())
        array = (array.astype(np.float32) - lo) / max(hi - lo, 1e-12) * 255.0
    return array.astype(np.uint8)


def overlay_heatmap(
    image: Union[np.ndarray, Image.Image],
    heatmap: np.ndarray,
    alpha: float = 0.40,
    cmap: str = "jet",
) -> np.ndarray:
    """Blend a normalized Grad-CAM heatmap with the original display image.

    Parameters
    ----------
    image:
        The original/preprocessed grayscale image (not the ImageNet-normalized
        classifier tensor). Accepted shapes are HxW, HxWx3, or 3xHxW.
    heatmap:
        Float CAM returned by GradCAMResult.heatmap, with values in [0, 1].
    alpha:
        Heatmap opacity in [0,1].
    cmap:
        Matplotlib colormap name.

    Returns
    -------
    np.ndarray
        RGB uint8 overlay.
    """
    if not 0.0 <= float(alpha) <= 1.0:
        raise ValueError("alpha must be between 0 and 1")
    base = _to_rgb_uint8(image)
    cam = np.asarray(heatmap, dtype=np.float32)
    if cam.ndim != 2:
        raise ValueError("heatmap must be a 2-D array")
    if cam.shape != base.shape[:2]:
        raise ValueError(
            f"heatmap shape {cam.shape} does not match image shape {base.shape[:2]}"
        )
    cam = np.clip(np.nan_to_num(cam, nan=0.0), 0.0, 1.0)
    color_map = plt.get_cmap(cmap)
    colored = (color_map(cam)[..., :3] * 255.0).astype(np.float32)
    blended = (1.0 - alpha) * base.astype(np.float32) + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)


def save_gradcam_figure(
    image: Union[np.ndarray, Image.Image],
    result: GradCAMResult,
    output_path: Union[str, Path],
    title: str = "Grad-CAM",
    alpha: float = 0.40,
    cmap: str = "jet",
    predicted_mask: np.ndarray = None,
) -> Path:
    """Save a publication-friendly Original / Heatmap / Overlay figure.

    For segmentation, pass ``result.predicted_mask`` (or a ground-truth mask)
    through ``predicted_mask`` to add a fourth panel.
    """
    base = _to_rgb_uint8(image)
    heatmap = np.asarray(result.heatmap, dtype=np.float32)
    overlay = overlay_heatmap(base, heatmap, alpha=alpha, cmap=cmap)

    ncols = 4 if predicted_mask is not None else 3
    fig, axes = plt.subplots(1, ncols, figsize=(5 * ncols, 4.5))
    if ncols == 1:
        axes = [axes]
    axes[0].imshow(base, cmap="gray")
    axes[0].set_title("Original image")
    axes[1].imshow(heatmap, cmap=cmap, vmin=0, vmax=1)
    axes[1].set_title("Grad-CAM heatmap")
    axes[2].imshow(overlay)
    axes[2].set_title("Grad-CAM overlay")
    if predicted_mask is not None:
        mask = np.asarray(predicted_mask)
        if mask.shape != base.shape[:2]:
            raise ValueError("predicted_mask shape must match the original image")
        axes[3].imshow(mask, cmap="gray", vmin=0, vmax=1)
        axes[3].set_title("Segmentation mask")

    for axis in axes:
        axis.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return path
