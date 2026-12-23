"""Raw-logit single-label classifier prediction."""
def scores(logits, labels: list[str]) -> dict:
    import torch

    if tuple(logits.shape) != (1, len(labels)) or not torch.isfinite(logits).all():
        raise RuntimeError("Invalid classifier output.")
    probabilities = logits[0].float().softmax(dim=0).detach().cpu().tolist()
    idx = max(range(len(labels)), key=probabilities.__getitem__)
    return {"predicted_class": labels[idx], "confidence": probabilities[idx],
            "probabilities": dict(zip(labels, probabilities))}


def predict(model, x, labels):
    import torch

    with torch.inference_mode():
        return scores(model(x), labels)
