"""Grad-CAM utilities for the kidney CT classification and segmentation models.

The functions in this module operate on an already constructed and loaded
PyTorch model. They do not load checkpoints or apply model-specific image
preprocessing.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional, Union

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class GradCAMResult:
    """Container returned by the Grad-CAM functions.

    Attributes
    ----------
    heatmap:
        Normalized float32 CAM with shape (input_height, input_width), values
        in [0, 1].
    target_score:
        Scalar logit-derived score used to compute the gradients.
    target_class:
        Target class index for classification or segmentation.
    probabilities:
        Classification softmax probabilities, or segmentation foreground
        probabilities. ``None`` when not applicable.
    predicted_mask:
        Binary segmentation prediction (uint8, H x W), or ``None``.
    selected_pixels:
        Number of segmentation pixels used to define the Grad-CAM objective.
    used_fallback:
        True when no predicted foreground pixels existed and the top-k
        highest-scoring pixels were used instead.
    """

    heatmap: np.ndarray
    target_score: float
    target_class: Optional[int] = None
    predicted_class: Optional[int] = None
    probabilities: Optional[np.ndarray] = None
    predicted_mask: Optional[np.ndarray] = None
    selected_pixels: Optional[int] = None
    used_fallback: bool = False


def get_target_layer(model: nn.Module, layer_name: str) -> nn.Module:
    """Resolve a dotted module path, including numeric Sequential indices.

    Examples for this repository:
        get_target_layer(classifier, "layer4.2")  # ResNet-50 final block
        get_target_layer(segmenter, "dec1")       # Modified U-Net final decoder
    """
    if not isinstance(layer_name, str) or not layer_name.strip():
        raise ValueError("layer_name must be a non-empty string")

    if hasattr(model, "get_submodule"):
        try:
            layer = model.get_submodule(layer_name)
        except AttributeError as exc:
            raise ValueError(
                f"Target layer '{layer_name}' was not found in {type(model).__name__}."
            ) from exc
        if not isinstance(layer, nn.Module):
            raise TypeError(f"'{layer_name}' does not resolve to a torch.nn.Module")
        return layer

    # Compatibility fallback for older PyTorch versions.
    current: Any = model
    for part in layer_name.split("."):
        if part.isdigit() and isinstance(current, (nn.Sequential, nn.ModuleList)):
            current = current[int(part)]
        elif hasattr(current, part):
            current = getattr(current, part)
        else:
            raise ValueError(
                f"Target layer '{layer_name}' was not found in {type(model).__name__}."
            )
    if not isinstance(current, nn.Module):
        raise TypeError(f"'{layer_name}' does not resolve to a torch.nn.Module")
    return current


def list_candidate_layers(model: nn.Module, last_n: int = 30) -> list:
    """Return names of the last Conv2d/ConvTranspose2d layers in a model."""
    if last_n <= 0:
        raise ValueError("last_n must be a positive integer")
    candidates = [
        name
        for name, module in model.named_modules()
        if name and isinstance(module, (nn.Conv2d, nn.ConvTranspose2d))
    ]
    return candidates[-last_n:]


def _extract_tensor(output: Any, output_key: Optional[str] = None) -> torch.Tensor:
    """Extract a tensor from common PyTorch model output containers."""
    if isinstance(output, torch.Tensor):
        tensor = output
    elif isinstance(output, dict):
        if output_key is not None:
            if output_key not in output:
                raise KeyError(f"Model output does not contain key '{output_key}'.")
            tensor = output[output_key]
        else:
            for key in ("logits", "out", "prediction", "pred"):
                if key in output and isinstance(output[key], torch.Tensor):
                    tensor = output[key]
                    break
            else:
                raise TypeError(
                    "Could not find a tensor in model output dict. Pass output_key explicitly."
                )
    elif isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        tensor = output[0]
    else:
        raise TypeError(
            "The model must return a Tensor, a tuple/list whose first item is a Tensor, "
            "or a dict containing a tensor under 'logits'/'out' (or output_key)."
        )
    return tensor


def _normalise_cam(cam: torch.Tensor) -> np.ndarray:
    """Min-max normalize one 2-D CAM and return a float32 NumPy array."""
    cam = torch.nan_to_num(cam.detach().float(), nan=0.0, posinf=0.0, neginf=0.0)
    cam = cam.clamp_min(0.0)
    minimum = cam.min()
    maximum = cam.max()
    value_range = maximum - minimum
    if not torch.isfinite(value_range) or float(value_range.item()) <= 1e-12:
        return np.zeros(tuple(cam.shape), dtype=np.float32)
    cam = (cam - minimum) / value_range
    return cam.cpu().numpy().astype(np.float32, copy=False)


def _compute_gradcam(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    score_builder,
    output_key: Optional[str] = None,
) -> tuple:
    """Run one forward pass and compute Grad-CAM with autograd.grad."""
    if not isinstance(model, nn.Module):
        raise TypeError("model must be a torch.nn.Module")
    if not isinstance(target_layer, nn.Module):
        raise TypeError("target_layer must be a torch.nn.Module")
    if not isinstance(input_tensor, torch.Tensor) or input_tensor.ndim != 4:
        raise ValueError("input_tensor must have shape [1, channels, height, width]")
    if input_tensor.shape[0] != 1:
        raise ValueError("Grad-CAM currently processes one image at a time (batch size must be 1)")
    if not input_tensor.is_floating_point():
        raise TypeError("input_tensor must be a floating-point tensor")
    try:
        model_device = next(model.parameters()).device
    except StopIteration:
        model_device = input_tensor.device
    if model_device != input_tensor.device:
        raise ValueError(
            f"input_tensor is on {input_tensor.device}, but the model is on {model_device}. "
            "Move the input to the same device as the model before calling Grad-CAM."
        )

    if torch.is_inference_mode_enabled():
        raise RuntimeError("Grad-CAM cannot run inside inference_mode().")
    if not any(module is target_layer for module in model.modules()):
        raise ValueError("Target layer must belong to the supplied model.")
    if not torch.isfinite(input_tensor).all():
        raise ValueError("Input must contain only finite values.")

    captured: Dict[str, torch.Tensor] = {}

    def forward_hook(_module, _inputs, output):
        activation = _extract_tensor(output)
        if activation.ndim != 4:
            raise ValueError(
                "The selected target layer must produce a 4-D feature map "
                "[batch, channels, height, width]. "
                f"Received shape {tuple(activation.shape)}."
            )
        captured["activation"] = activation

    handle = target_layer.register_forward_hook(forward_hook)
    # Preserve each module's original train/eval flag. This matters for models
    # that intentionally keep selected BatchNorm layers in eval mode.
    training_states = [(module, module.training) for module in model.modules()]
    try:
        model.eval()
        with torch.enable_grad():
            # autograd.grad below computes only the requested activation gradient;
            # parameter .grad buffers are not accumulated or cleared.
            output = model(input_tensor.detach().requires_grad_(True))
            output_tensor = _extract_tensor(output, output_key=output_key)
            if not torch.isfinite(output_tensor).all():
                raise RuntimeError("Model produced non-finite logits.")
            if "activation" not in captured:
                raise RuntimeError(
                    "The selected target layer was not executed during the model forward pass."
                )
            activation = captured["activation"]
            if not activation.requires_grad:
                raise RuntimeError(
                    "The target-layer activation does not require gradients. "
                    "Check that Grad-CAM is not being run under inference_mode()."
                )

            score, metadata = score_builder(output_tensor)
            if score.ndim != 0:
                raise RuntimeError("The Grad-CAM target objective must be a scalar.")

            gradients = torch.autograd.grad(
                outputs=score,
                inputs=activation,
                retain_graph=False,
                create_graph=False,
                allow_unused=False,
            )[0]

            if not torch.isfinite(gradients).all():
                raise RuntimeError("Grad-CAM produced non-finite gradients.")

            # Standard Grad-CAM: channel weights are spatially averaged gradients.
            weights = gradients.mean(dim=(2, 3), keepdim=True)
            cam = F.relu((weights * activation).sum(dim=1, keepdim=True))
            cam = F.interpolate(
                cam,
                size=input_tensor.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )[0, 0]
            heatmap = _normalise_cam(cam)
            target_score = float(score.detach().float().cpu().item())
    finally:
        handle.remove()
        # Restore per-module state without recursively overwriting child flags.
        for module, was_training in training_states:
            module.training = was_training

    metadata["heatmap"] = heatmap
    metadata["target_score"] = target_score
    return metadata


def gradcam_classification(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_class: Optional[int] = None,
    output_key: Optional[str] = None,
) -> GradCAMResult:
    """Generate Grad-CAM for the repository's four-class classifier.

    The notebook's executable model factory sets ``ARCH = 'resnet50'`` and
    returns four raw logits. The recommended target layer is
    ``model.layer4[-1]`` (equivalently ``get_target_layer(model, 'layer4.2')``).

    Parameters
    ----------
    input_tensor:
        One already-preprocessed classifier tensor [1, 3, 512, 512]. Use the
        exact letterbox/Gray3/ImageNet-normalization pipeline from the notebook.
    target_class:
        Class index to explain. If None, explains the model's predicted class.
    """

    def build_score(output_tensor: torch.Tensor):
        if output_tensor.ndim != 2 or output_tensor.shape[0] != 1:
            raise ValueError(
                "Classification model output must have shape [1, num_classes]; "
                f"received {tuple(output_tensor.shape)}."
            )
        logits = output_tensor.float()
        predicted_class = int(logits.argmax(dim=1).item())
        class_index = predicted_class if target_class is None else int(target_class)
        if not 0 <= class_index < logits.shape[1]:
            raise ValueError(
                f"target_class={class_index} is outside [0, {logits.shape[1] - 1}]."
            )
        score = logits[0, class_index]
        probabilities = torch.softmax(logits[0].detach(), dim=0).cpu().numpy().astype(np.float32)
        return score, {
            "target_class": class_index,
            "predicted_class": predicted_class,
            "probabilities": probabilities,
        }

    result = _compute_gradcam(
        model=model,
        input_tensor=input_tensor,
        target_layer=target_layer,
        score_builder=build_score,
        output_key=output_key,
    )
    return GradCAMResult(
        heatmap=result["heatmap"],
        target_score=result["target_score"],
        target_class=result["target_class"],
        predicted_class=result["predicted_class"],
        probabilities=result["probabilities"],
    )


def gradcam_segmentation(
    model: nn.Module,
    input_tensor: torch.Tensor,
    target_layer: nn.Module,
    target_class: int = 1,
    threshold: float = 0.5,
    target_mask: Optional[Union[np.ndarray, torch.Tensor]] = None,
    topk_fraction: float = 0.05,
    output_key: Optional[str] = None,
) -> GradCAMResult:
    """Generate Grad-CAM for a binary or multi-class segmentation model.

    For this repository's Modified U-Net, the output is one foreground-logit
    channel [1, 1, 512, 512], and ``target_layer=model.dec1`` is recommended.
    ``target_class=1`` therefore denotes the kidney-stone foreground.

    If target_mask is omitted, the objective is the mean target-class logit
    over the model-predicted foreground. If that prediction is empty, the
    highest-scoring ``topk_fraction`` of pixels are used as a documented
    fallback. Supplying target_mask instead explains evidence within that
    supplied region (e.g. a ground-truth mask for retrospective analysis).
    """
    if not 0.0 <= float(threshold) <= 1.0:
        raise ValueError("threshold must be between 0 and 1")
    if not 0.0 < float(topk_fraction) <= 1.0:
        raise ValueError("topk_fraction must be in the interval (0, 1]")

    supplied_mask = None
    if target_mask is not None:
        supplied_mask = torch.as_tensor(target_mask)
        if supplied_mask.ndim == 2:
            supplied_mask = supplied_mask[None, None, ...]
        elif supplied_mask.ndim == 3:
            # Accept [1,H,W] only; reject ambiguous [C,H,W] inputs.
            if supplied_mask.shape[0] != 1:
                raise ValueError("A 3-D target_mask must have shape [1, H, W].")
            supplied_mask = supplied_mask[None, ...]
        if supplied_mask.ndim != 4 or supplied_mask.shape[0] != 1 or supplied_mask.shape[1] != 1:
            raise ValueError("target_mask must have shape [H,W], [1,H,W], or [1,1,H,W].")

    def build_score(output_tensor: torch.Tensor):
        if output_tensor.ndim != 4 or output_tensor.shape[0] != 1:
            raise ValueError(
                "Segmentation model output must have shape [1, channels, height, width]; "
                f"received {tuple(output_tensor.shape)}."
            )
        logits = output_tensor.float()
        channels = logits.shape[1]

        if channels == 1:
            if int(target_class) != 1:
                raise ValueError(
                    "This model has one sigmoid output channel. Use target_class=1 "
                    "for the kidney-stone foreground; background is implicit."
                )
            target_logits = logits[:, 0]
            probabilities = torch.sigmoid(target_logits)
        else:
            if not 0 <= int(target_class) < channels:
                raise ValueError(f"target_class must be in [0, {channels - 1}].")
            target_logits = logits[:, int(target_class)]
            probabilities = torch.softmax(logits, dim=1)[:, int(target_class)]

        predicted_mask = probabilities >= float(threshold)
        used_fallback = False

        if supplied_mask is not None:
            region = supplied_mask.to(device=logits.device, dtype=torch.float32)
            if region.shape[-2:] != logits.shape[-2:]:
                region = F.interpolate(region, size=logits.shape[-2:], mode="nearest")
            region = region[0, 0] > 0.5
            if not bool(region.any().item()):
                raise ValueError("target_mask is empty; Grad-CAM needs a non-empty target region.")
        else:
            region = predicted_mask[0]
            if not bool(region.any().item()):
                used_fallback = True
                flat = target_logits[0].reshape(-1)
                k = max(1, int(np.ceil(flat.numel() * float(topk_fraction))))
                indices = torch.topk(flat, k=k, largest=True, sorted=False).indices
                region = torch.zeros_like(flat, dtype=torch.bool)
                region[indices] = True
                region = region.reshape_as(target_logits[0])

        selected_logits = target_logits[0][region]
        score = selected_logits.mean()
        return score, {
            "target_class": int(target_class),
            "probabilities": probabilities[0].detach().cpu().numpy().astype(np.float32),
            "predicted_mask": predicted_mask[0].detach().cpu().numpy().astype(np.uint8),
            "selected_pixels": int(region.sum().item()),
            "used_fallback": used_fallback,
        }

    result = _compute_gradcam(
        model=model,
        input_tensor=input_tensor,
        target_layer=target_layer,
        score_builder=build_score,
        output_key=output_key,
    )
    return GradCAMResult(
        heatmap=result["heatmap"],
        target_score=result["target_score"],
        target_class=result["target_class"],
        probabilities=result["probabilities"],
        predicted_mask=result["predicted_mask"],
        selected_pixels=result["selected_pixels"],
        used_fallback=result["used_fallback"],
    )
