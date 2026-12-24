"""Explain the three MobileNetV2 predictions for a single meal photo."""

import base64
from io import BytesIO

import torch
from torch.nn import functional as F
from torchvision.transforms.functional import to_pil_image

from recognition_data import prediction_choices


def grad_cam(features, classifier, index, size):
    # Start at the frozen feature maps. We only need gradients for this dish.
    maps = features.detach().requires_grad_(True)
    scores = classifier(maps.mean(dim=(2, 3)))
    gradients, = torch.autograd.grad(scores[0, index], maps)
    weights = gradients.mean(dim=(2, 3), keepdim=True)
    heat = (weights * maps).sum(dim=1, keepdim=True).relu()
    heat = F.interpolate(heat, size=size, mode="bilinear", align_corners=False)
    return (heat / heat.max().clamp_min(1e-12)).detach()[0, 0]


def png(tensor):
    buffer = BytesIO()
    to_pil_image(tensor).save(buffer, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def explain_photo(model, labels, photo, transform):
    with torch.no_grad():
        features = model.features(photo.unsqueeze(0))
        logits = model.classifier(features.mean(dim=(2, 3)))
        guesses = prediction_choices(labels, logits[0].softmax(dim=0), limit=3)

    # Undo normalization on the exact crop the model saw, including phone rotation.
    mean = photo.new_tensor(transform.mean)[:, None, None]
    std = photo.new_tensor(transform.std)[:, None, None]
    crop = (photo * std + mean).clamp(0, 1)
    for guess in guesses:
        index = labels.index(guess["dish"])
        heat = grad_cam(features, model.classifier, index, photo.shape[-2:])
        if not heat.any():
            guess["overlay"] = None
            continue
        # Yellow fades to red as support increases. Keep weak areas transparent.
        color = torch.stack([torch.ones_like(heat), 1 - heat, torch.zeros_like(heat)])
        guess["overlay"] = png(torch.lerp(crop, color, 0.75 * heat))
    return {"crop": png(crop), "guesses": guesses}
