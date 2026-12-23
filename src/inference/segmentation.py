"""Binary foreground prediction from original U-Net logits."""
def predict(model, x, threshold: float):
    import torch

    with torch.inference_mode():
        logits = model(x)
        if tuple(logits.shape) != (1, 1, *x.shape[-2:]) or not torch.isfinite(logits).all():
            raise RuntimeError("Invalid segmentation output.")
        probabilities = logits[0, 0].float().sigmoid()
        return (probabilities >= threshold).to(torch.uint8).cpu().numpy()
