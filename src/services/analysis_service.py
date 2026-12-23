"""Coordinate preprocessing, normal prediction and opt-in Grad-CAM."""
from pathlib import Path

import numpy as np
from PIL import Image

from .. import config
from ..utils import png
from ..preprocessing import classification as cp, segmentation as sp
from ..inference import classification as ci, segmentation as si
from ..inference.postprocessing import postprocess
from .model_registry import registry


class AnalysisService:
    def __init__(self, models=registry):
        self.models = models

    def classify(self, image: Image.Image, explain=False, target_class=None):
        with self.models.lock:
            model, meta, device = self.models.get("classification")
            x, gray, mapping = cp.prepare(image, meta)
            x = x.to(device)
            labels = meta["class_names"]
            result = {"original": png(gray), "model": meta, "device": str(device)}
            if not explain:
                return result | ci.predict(model, x, labels)
            from ..explainability import gradcam_classification, get_target_layer
            if target_class is not None and target_class not in labels:
                raise ValueError("Target class must match a checkpoint class name.")
            layer = "layer4.2"
            cam = gradcam_classification(model, x, get_target_layer(model, layer),
                                         None if target_class is None else labels.index(target_class))
            heatmap = np.clip(mapping.restore(cam.heatmap), 0, 1)
            probs = dict(zip(labels, cam.probabilities.tolist()))
            predicted = labels[cam.predicted_class]
            return result | {"predicted_class": predicted, "confidence": probs[predicted],
                             "probabilities": probs, "target_class": labels[cam.target_class],
                             "target_score": cam.target_score, "target_layer": layer,
                             "note": config.CAM_NOTE} | self.visualize(gray, heatmap)

    def segment(self, image: Image.Image, explain=False):
        with self.models.lock:
            model, meta, device = self.models.get("segmentation")
            x, gray = sp.prepare(image)
            x = x.to(device)
            result = {"original": png(gray), "model": meta, "device": str(device),
                      "threshold": config.SEG_THRESHOLD, "threshold_source": config.THRESHOLD_SOURCE,
                      "resized_input": gray.size != config.SIZE}
            if not explain:
                return result | postprocess(gray, si.predict(model, x, config.SEG_THRESHOLD))
            from ..explainability import gradcam_segmentation, get_target_layer
            layer = "dec1"
            cam = gradcam_segmentation(model, x, get_target_layer(model, layer),
                                       threshold=config.SEG_THRESHOLD)
            heatmap = np.clip(sp.restore(cam.heatmap, gray.size), 0, 1)
            # Avoid collision between segmentation overlay and Grad-CAM overlay.
            return result | postprocess(gray, cam.predicted_mask) | {
                "target_class": "Stone foreground", "target_score": cam.target_score,
                "target_layer": layer, "selected_pixels": cam.selected_pixels,
                "used_fallback": cam.used_fallback, "note": config.CAM_NOTE
            } | self.visualize(gray, heatmap)

    @staticmethod
    def visualize(gray, heatmap):
        from matplotlib import colormaps
        from ..explainability import overlay_heatmap
        colors = (colormaps["jet"](heatmap)[..., :3] * 255).astype(np.uint8)
        return {"heatmap": png(colors), "heatmap_gray": png((heatmap * 255).astype(np.uint8)),
                "cam_overlay": png(overlay_heatmap(gray, heatmap))}

    @staticmethod
    def export_figure(gray, cam, output_path: Path, mask=None):
        """Explicit offline export only; the HTTP API never writes images."""
        from ..explainability import save_gradcam_figure
        return save_gradcam_figure(gray, cam, output_path, predicted_mask=mask)


service = AnalysisService()
