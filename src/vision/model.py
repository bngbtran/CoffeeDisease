"""Classifier definition. The exported network returns logits *and* the last feature map so that the
serving side can compute a Class Activation Map (CAM) without gradients."""

from __future__ import annotations

import torch
from torch import nn
from torchvision import models


class CamClassifier(nn.Module):
    """Backbone features -> global average pool -> dropout -> linear.

    ``forward`` returns ``(logits, features)``; ``features`` has shape (N, C, h, w). Because the head is
    pooling + linear, ``CAM_c = sum_k W[c, k] * features[k]`` is exact.
    """

    def __init__(self, features: nn.Module, in_features: int, num_classes: int, dropout: float = 0.2) -> None:
        super().__init__()
        self.features = features
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(in_features, num_classes)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        fmap = self.features(x)
        logits = self.fc(self.dropout(torch.flatten(self.pool(fmap), 1)))
        return logits, fmap


def build_model(arch: str, num_classes: int, pretrained: bool = True) -> CamClassifier:
    if arch == "efficientnet_b0":
        base = models.efficientnet_b0(weights="IMAGENET1K_V1" if pretrained else None)
        return CamClassifier(base.features, base.classifier[1].in_features, num_classes)
    if arch == "mobilenet_v3_large":
        base = models.mobilenet_v3_large(weights="IMAGENET1K_V2" if pretrained else None)
        return CamClassifier(base.features, base.classifier[0].in_features, num_classes)
    raise ValueError(f"unsupported arch: {arch}")


def set_backbone_trainable(model: CamClassifier, trainable: bool) -> None:
    for p in model.features.parameters():
        p.requires_grad = trainable
