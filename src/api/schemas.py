"""Public response contracts for the imaging API."""
from typing import Any
from pydantic import BaseModel


class Region(BaseModel):
    id: int
    bbox: list[int]
    pixels: int
    centroid: list[float]


class Prediction(BaseModel):
    original: str
    model: dict[str, Any]
    device: str


class Classification(Prediction):
    predicted_class: str
    confidence: float
    probabilities: dict[str, float]


class Segmentation(Prediction):
    mask: str
    overlay: str
    contours: str
    boxes: str
    regions: list[Region]
    region_count: int
    foreground_pixels: int
    image_size: list[int]
    mask_size: list[int]
    model_mask_size: list[int]
    coordinate_convention: str
    threshold: float
    threshold_source: str
    resized_input: bool


class Explainability(BaseModel):
    target_class: str
    target_score: float
    target_layer: str
    heatmap: str
    heatmap_gray: str
    cam_overlay: str
    note: str


class ClassificationCAM(Classification, Explainability):
    pass


class SegmentationCAM(Segmentation, Explainability):
    selected_pixels: int
    used_fallback: bool


class Analysis(BaseModel):
    classification: Classification
    segmentation: Segmentation


class Health(BaseModel):
    status: str
    device: str
    runtime_available: bool
    models: dict[str, dict[str, Any]]
    threshold: float
    threshold_source: str
    input_size: list[int]
    target_layers: dict[str, str]
