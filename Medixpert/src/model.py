"""
STEP 4: Model Selection (Transfer Learning)

This module provides transfer-learning models for diabetic retinopathy classification.
Supported backbones:
- ResNet50
- EfficientNet-B0 (lightweight default)

Both models are loaded with ImageNet pretrained weights and adapted for 5-class output.
"""

from typing import Tuple

import torch
import torch.nn as nn
from torchvision import models


NUM_CLASSES = 5
CLASS_NAMES = ["No DR", "Mild", "Moderate", "Severe", "Proliferative"]


def build_resnet50(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Build a ResNet50 model and replace final layer for DR classification."""
    weights = models.ResNet50_Weights.DEFAULT if pretrained else None
    model = models.resnet50(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def build_efficientnet_b0(num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Build an EfficientNet-B0 model and replace classifier head."""
    weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
    model = models.efficientnet_b0(weights=weights)

    in_features = model.classifier[1].in_features
    model.classifier[1] = nn.Linear(in_features, num_classes)
    return model


def freeze_backbone(model: nn.Module, model_name: str) -> None:
    """
    Freeze feature extractor parameters; keep classifier head trainable.

    This is phase-1 transfer learning: train only the new classification head first.
    """
    for param in model.parameters():
        param.requires_grad = False

    if model_name == "resnet50":
        for param in model.fc.parameters():
            param.requires_grad = True
    elif model_name == "efficientnet_b0":
        for param in model.classifier.parameters():
            param.requires_grad = True


def unfreeze_all(model: nn.Module) -> None:
    """Unfreeze all parameters for full fine-tuning."""
    for param in model.parameters():
        param.requires_grad = True


def count_parameters(model: nn.Module) -> Tuple[int, int]:
    """Return total and trainable parameter counts."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable


def get_model(model_name: str = "resnet50", num_classes: int = NUM_CLASSES, pretrained: bool = True) -> nn.Module:
    """Factory function to build selected model."""
    model_name = model_name.lower().strip()

    if model_name == "resnet50":
        return build_resnet50(num_classes=num_classes, pretrained=pretrained)
    if model_name == "efficientnet_b0":
        return build_efficientnet_b0(num_classes=num_classes, pretrained=pretrained)

    raise ValueError(f"Unsupported model_name='{model_name}'. Use 'resnet50' or 'efficientnet_b0'.")


def explain_transfer_learning() -> str:
    """Beginner-friendly explanation for why transfer learning is preferred here."""
    return (
        "Transfer learning is better than training from scratch for this project because:\n"
        "1. Pretrained models already learned useful visual features (edges, textures, patterns) from millions of images.\n"
        "2. Your dataset is relatively small, so training from scratch would overfit and require much more data.\n"
        "3. Training is much faster and more stable when starting from pretrained weights.\n"
        "4. In medical imaging tasks, transfer learning usually gives higher accuracy with less compute."
    )


def _smoke_test() -> None:
    """Quick local check that output shape is [batch_size, 5]."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    x = torch.randn(2, 3, 224, 224).to(device)

    for name in ["resnet50", "efficientnet_b0"]:
        model = get_model(name, num_classes=NUM_CLASSES, pretrained=False).to(device)

        with torch.no_grad():
            y = model(x)

        total, trainable = count_parameters(model)
        print(f"[{name}] output shape: {tuple(y.shape)} | total params: {total:,} | trainable params: {trainable:,}")

        freeze_backbone(model, name)
        _, trainable_frozen = count_parameters(model)
        print(f"[{name}] trainable params after freezing backbone: {trainable_frozen:,}")

    print("\nTransfer Learning Explanation:")
    print(explain_transfer_learning())


if __name__ == "__main__":
    _smoke_test()
