"""Explainability tools for the kidney stone classification/segmentation project."""

from .explainability import (
    GradCAMResult,
    get_target_layer,
    gradcam_classification,
    gradcam_segmentation,
    list_candidate_layers,
    overlay_heatmap,
    save_gradcam_figure,
)

__all__ = [
    "GradCAMResult",
    "get_target_layer",
    "gradcam_classification",
    "gradcam_segmentation",
    "list_candidate_layers",
    "overlay_heatmap",
    "save_gradcam_figure",
]
