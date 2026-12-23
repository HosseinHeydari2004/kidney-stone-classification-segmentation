import numpy as np
import pytest
import torch

from src.explainability import get_target_layer, gradcam_classification, gradcam_segmentation, list_candidate_layers
from test_grad_cam import TinyClassifier, TinySegmenter

torch.set_num_threads(2)


def test_layer_state_hooks_and_no_parameter_gradients():
    model = TinyClassifier().train()
    model.features[0].eval()
    layer = get_target_layer(model, "features.3")
    states = [m.training for m in model.modules()]
    n_hooks = len(layer._forward_hooks)
    with torch.no_grad():
        result = gradcam_classification(model, torch.rand(1, 3, 32, 48), layer, 3)
    assert result.target_class == 3
    assert result.heatmap.shape == (32, 48)
    assert np.isfinite(result.heatmap).all()
    assert 0 <= result.heatmap.min() <= result.heatmap.max() <= 1
    assert all(p.grad is None for p in model.parameters())
    assert len(layer._forward_hooks) == n_hooks
    assert [m.training for m in model.modules()] == states
    assert "features.2" in list_candidate_layers(model)


def test_invalid_layer_target_and_input():
    m = TinyClassifier().train()
    layer = m.features[3]
    with pytest.raises(ValueError):
        get_target_layer(m, "missing")
    with pytest.raises(ValueError):
        gradcam_classification(m, torch.rand(2, 3, 32, 32), layer)
    with pytest.raises(ValueError):
        gradcam_classification(m, torch.rand(1, 3, 32, 32), layer, 4)
    assert not layer._forward_hooks and m.training
    with torch.inference_mode(), pytest.raises(RuntimeError):
        gradcam_classification(m, torch.rand(1, 3, 32, 32), layer)


def test_segmentation_empty_target_and_fallback():
    model = TinySegmenter()
    with torch.no_grad():
        model.output_layer.weight.zero_()
        model.output_layer.bias.fill_(-20)
    x = torch.rand(1, 1, 20, 20)
    cam = gradcam_segmentation(model, x, model.dec1, threshold=.1)
    assert cam.used_fallback and cam.selected_pixels == 20
    assert not cam.predicted_mask.any()
    with pytest.raises(ValueError):
        gradcam_segmentation(model, x, model.dec1, target_mask=np.zeros((20, 20)))
    assert not model.dec1._forward_hooks
