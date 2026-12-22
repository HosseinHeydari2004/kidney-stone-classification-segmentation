"""Public explainability API for classification and segmentation."""

from .grad_cam import (
    GradCAMResult,
    get_target_layer,
    gradcam_classification,
    gradcam_segmentation,
    list_candidate_layers,
)
from .visualization import (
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
