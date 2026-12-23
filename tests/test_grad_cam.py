"""Small architecture-independent smoke tests for the Grad-CAM module."""

import sys
from pathlib import Path

import torch
from torch import nn

# Allows running this file directly from the repository root.
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.explainability import (  # noqa: E402
    get_target_layer,
    gradcam_classification,
    gradcam_segmentation,
)


class TinyClassifier(nn.Module):
    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 8, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(8, 12, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.AdaptiveAvgPool2d(1),
        )
        self.fc = nn.Linear(12, 4)

    def forward(self, x):
        return self.fc(self.features(x).flatten(1))


class TinySegmenter(nn.Module):
    def __init__(self):
        super().__init__()
        self.dec1 = nn.Sequential(
            nn.Conv2d(1, 8, 3, padding=1),
            nn.ReLU(inplace=False),
            nn.Conv2d(8, 8, 3, padding=1),
            nn.ReLU(inplace=False),
        )
        self.output_layer = nn.Conv2d(8, 1, 1)

    def forward(self, x):
        return self.output_layer(self.dec1(x))


def main():
    torch.manual_seed(7)

    classifier = TinyClassifier().eval()
    x_cls = torch.rand(1, 3, 64, 64)
    cls_cam = gradcam_classification(
        classifier,
        x_cls,
        get_target_layer(classifier, "features.3"),
    )
    assert cls_cam.heatmap.shape == (64, 64)
    assert cls_cam.heatmap.min() >= 0 and cls_cam.heatmap.max() <= 1
    assert cls_cam.probabilities.shape == (4,)

    segmenter = TinySegmenter().eval()
    x_seg = torch.rand(1, 1, 64, 64)
    seg_cam = gradcam_segmentation(
        segmenter,
        x_seg,
        get_target_layer(segmenter, "dec1"),
        target_class=1,
        threshold=0.5,
    )
    assert seg_cam.heatmap.shape == (64, 64)
    assert seg_cam.predicted_mask.shape == (64, 64)

    # Explicit target region path (as used for retrospective GT-region analysis).
    gt = torch.zeros(64, 64)
    gt[20:35, 25:40] = 1
    seg_cam_gt = gradcam_segmentation(
        segmenter,
        x_seg,
        segmenter.dec1,
        target_mask=gt,
    )
    assert seg_cam_gt.selected_pixels == int(gt.sum().item())

    # Empty predictions trigger the documented top-k fallback instead of a crash.
    with torch.no_grad():
        segmenter.output_layer.weight.zero_()
        segmenter.output_layer.bias.fill_(-20.0)
    fallback_cam = gradcam_segmentation(
        segmenter, x_seg, segmenter.dec1, target_class=1, threshold=0.5
    )
    assert fallback_cam.used_fallback is True
    assert fallback_cam.selected_pixels > 0

    print("All Grad-CAM smoke tests passed.")


if __name__ == "__main__":
    main()


def test_original_smoke_suite():
    main()
