"""Thread-safe lazy loading. Never expose an untrained model to inference."""
from threading import RLock
import logging
import os

from .. import config

logger = logging.getLogger(__name__)


class ModelUnavailable(RuntimeError):
    pass


def detect_device():
    import torch

    requested = os.getenv("DEVICE", "auto")
    available = {"cpu": True, "cuda": torch.cuda.is_available(),
                 "mps": torch.backends.mps.is_available()}
    if requested == "auto":
        requested = next(name for name in ("cuda", "mps", "cpu") if available[name])
    if not available.get(requested, False):
        raise ModelUnavailable(f"Requested device {requested} is not available.")
    return torch.device(requested)


def validate_classifier_metadata(ck: dict) -> dict:
    keys = ("class_names", "img_size", "autocontrast", "letterbox_fill", "mean", "std")
    missing = [key for key in keys if key not in ck]
    if missing:
        raise ValueError("Classifier checkpoint missing metadata: " + ", ".join(missing))
    meta = {key: ck[key] for key in keys}
    if set(meta["class_names"]) != {"Cyst", "Normal", "Stone", "Tumor"} or len(meta["class_names"]) != 4:
        raise ValueError("Expected the four documented classifier labels.")
    if tuple(meta["img_size"]) != config.SIZE or ck.get("arch", "resnet50") != "resnet50":
        raise ValueError("Unexpected classifier architecture or image size.")
    import math
    if len(meta["mean"]) != 3 or len(meta["std"]) != 3 or not all(
        math.isfinite(float(v)) for v in [*meta["mean"], *meta["std"]]
    ) or not all(float(v) > 0 for v in meta["std"]):
        raise ValueError("Invalid normalization metadata.")
    meta.update(arch="resnet50", strategy=ck.get("strategy"),
                fc_dropout=float(ck.get("fc_dropout", 0.0)), best_epoch=ck.get("best_epoch"))
    return meta


class Registry:
    def __init__(self):
        self.lock = RLock()  # serializes inference and Grad-CAM hooks
        self.loaded = {}
        self.errors = {}
        self.paths = {"classification": config.CLASSIFIER_PATH, "segmentation": config.SEGMENTER_PATH}

    def get(self, kind: str):
        with self.lock:
            if kind in self.loaded:
                return self.loaded[kind]
            path = self.paths[kind]
            if not path.is_file():
                raise ModelUnavailable(f"Missing checkpoint: {path.name}. Place the original trained checkpoint in models/.")
            try:
                import torch
                device = detect_device()
                ck = torch.load(path, map_location="cpu", weights_only=True)
                if kind == "classification":
                    from ..models.resnet50 import build_classifier
                    meta = validate_classifier_metadata(ck)
                    model = build_classifier(4, meta["fc_dropout"])
                else:
                    from ..models.modified_unet import ModifiedUNet
                    if ck.get("architecture", "ModifiedUNet") != "ModifiedUNet":
                        raise ValueError("Unexpected segmentation architecture.")
                    meta = {"arch": "ModifiedUNet", "img_size": list(config.SIZE),
                            "best_epoch": ck.get("epoch")}
                    model = ModifiedUNet()
                model.load_state_dict(ck["model_state_dict"], strict=True)
                model.to(device).eval()
                self.loaded[kind] = (model, meta, device)
                self.errors.pop(kind, None)
                return self.loaded[kind]
            except Exception as exc:
                logger.warning("Checkpoint load failed for %s (%s)", kind, type(exc).__name__)
                self.errors[kind] = "Checkpoint or runtime incompatible; check server dependencies and original weights."
                raise ModelUnavailable(self.errors[kind]) from exc

    def health(self):
        try:
            device = str(detect_device())
            runtime = True
        except (ImportError, RuntimeError, ModelUnavailable):
            device, runtime = "unavailable", False
        with self.lock:
            models = {}
            for kind, path in self.paths.items():
                models[kind] = {
                    "checkpoint": path.name, "checkpoint_present": path.is_file(),
                    "status": "loaded" if kind in self.loaded else
                              "error" if kind in self.errors else
                              "not_loaded" if path.is_file() else "missing",
                    "metadata": self.loaded[kind][1] if kind in self.loaded else None,
                    "error": self.errors.get(kind),
                }
        return {"status": "ok", "device": device, "runtime_available": runtime, "models": models,
                "threshold": config.SEG_THRESHOLD, "threshold_source": config.THRESHOLD_SOURCE,
                "input_size": list(config.SIZE),
                "target_layers": {"classification": "layer4.2", "segmentation": "dec1"}}


registry = Registry()
