import io
from threading import RLock
import numpy as np
import pytest
import torch
from PIL import Image

from src import config
from src.models.modified_unet import ModifiedUNet
from src.models.resnet50 import build_classifier
from src.preprocessing.classification import prepare as cls_prepare
from src.preprocessing.segmentation import prepare as seg_prepare
from src.inference.postprocessing import postprocess
from src.services.model_registry import Registry, ModelUnavailable, detect_device, validate_classifier_metadata
from src.services.analysis_service import AnalysisService
from src.inference import segmentation
from src.inference import classification
from src.utils import decode_image
from test_grad_cam import TinyClassifier, TinySegmenter

torch.set_num_threads(2)
META = dict(class_names=["Cyst","Normal","Stone","Tumor"], img_size=[512,512],
            autocontrast=None, letterbox_fill=0, mean=[.485,.456,.406],
            std=[.229,.224,.225], arch="resnet50")


def test_architectures():
    c = build_classifier()
    s = ModifiedUNet()
    assert c.fc.out_features == 4 and len(c.layer4) == 3
    assert sum(p.numel() for p in s.parameters()) == 1942289
    with torch.inference_mode():
        assert c.eval()(torch.zeros(1,3,64,64)).shape == (1,4)
        assert s.eval()(torch.zeros(1,1,64,64)).shape == (1,1,64,64)


def test_preprocessing_and_mapping():
    image = Image.new("L", (300, 150), 255)
    x, gray, mapping = cls_prepare(image, META)
    assert x.shape == (1,3,512,512)
    assert mapping.height == 256 and mapping.top == 128
    assert x[0,0,0,0].item() == pytest.approx(-.485/.229)
    assert x[0,0,256,256].item() == pytest.approx((1-.485)/.229)
    cam = np.zeros((512,512),dtype=np.float32)
    cam[128:384,:] = 1
    assert np.all(mapping.restore(cam) == 1)
    y, _ = seg_prepare(image)
    assert y.shape == (1,1,512,512) and y.min() == 1


def test_postprocessing():
    mask = np.zeros((512,512),dtype=np.uint8)
    mask[0:128,0:128] = 1
    mask[256:384,256:384] = 1
    data = postprocess(Image.new("L",(100,200)), mask)
    assert data["image_size"] == [100,200]
    assert data["region_count"] == 2
    assert data["regions"][0]["bbox"] == [0,0,25,50]
    assert data["regions"][1]["bbox"] == [50,100,75,150]
    assert postprocess(Image.new("L",(20,20)), np.zeros_like(mask))["regions"] == []


def test_device_and_checkpoint_validation(monkeypatch, tmp_path):
    monkeypatch.setenv("DEVICE", "cpu")
    assert str(detect_device()) == "cpu"
    assert validate_classifier_metadata(META)["class_names"] == META["class_names"]
    with pytest.raises(ValueError):
        validate_classifier_metadata({})
    registry = Registry()
    registry.paths["classification"] = tmp_path / "missing.pt"
    with pytest.raises(ModelUnavailable):
        registry.get("classification")


def test_model_loading_strict_and_cache(monkeypatch, tmp_path):
    # Isolated in-memory test doubles, no fabricated model artifacts are written.
    registry = Registry()
    path = tmp_path / "fixture"
    path.touch()
    registry.paths["classification"] = path
    tiny = TinyClassifier()
    monkeypatch.setattr("src.models.resnet50.build_classifier", lambda *args: TinyClassifier())
    calls = []
    def load(*args, **kwargs):
        calls.append(kwargs)
        return META | {"model_state_dict": tiny.state_dict()}
    monkeypatch.setattr(torch, "load", load)
    a = registry.get("classification")
    assert registry.get("classification") is a and len(calls) == 1
    assert calls[0]["weights_only"] is True and not a[0].training
    registry.loaded.clear()
    monkeypatch.setattr(torch, "load", lambda *args, **kwargs: META | {"model_state_dict": {}})
    with pytest.raises(ModelUnavailable):
        registry.get("classification")


def test_isolated_inference():
    cls = TinyClassifier().eval()
    seg = TinySegmenter().eval()
    data = classification.predict(cls, torch.rand(1,3,32,32), META["class_names"])
    assert sum(data["probabilities"].values()) == pytest.approx(1)
    assert data["predicted_class"] in META["class_names"]
    with torch.no_grad():
        seg.output_layer.weight.zero_()
        seg.output_layer.bias.fill_(-1)
    assert segmentation.predict(seg, torch.rand(1,1,32,32), .1).all()
    assert not segmentation.predict(seg, torch.rand(1,1,32,32), .5).any()


@pytest.mark.parametrize("kind", ["classification", "segmentation"])
def test_real_checkpoint_inference_and_cam(kind):
    registry = Registry()
    if not registry.paths[kind].is_file():
        pytest.skip("Original trained checkpoint unavailable")
    service = AnalysisService(registry)
    image = Image.new("L", (512,512), 60)
    if kind == "classification":
        result = service.classify(image)
        cam = service.classify(image, explain=True)
        assert result["predicted_class"] == cam["predicted_class"]
    else:
        result = service.segment(image)
        cam = service.segment(image, explain=True)
        assert result["mask"] == cam["mask"]
    assert cam["heatmap"].startswith("data:image/png;base64,")


def test_original_architecture_gradcam_at_research_resolution():
    """Untrained architecture-only smoke test; never a runtime checkpoint."""
    from src.explainability import gradcam_classification, gradcam_segmentation
    c = build_classifier().eval()
    s = ModifiedUNet().eval()
    cls_cam = gradcam_classification(c, torch.zeros(1,3,512,512), c.layer4[-1])
    seg_cam = gradcam_segmentation(s, torch.zeros(1,1,512,512), s.dec1, threshold=.1)
    assert cls_cam.heatmap.shape == seg_cam.heatmap.shape == (512,512)
    assert seg_cam.predicted_mask.shape == (512,512)
    assert np.isfinite(cls_cam.heatmap).all() and np.isfinite(seg_cam.heatmap).all()
