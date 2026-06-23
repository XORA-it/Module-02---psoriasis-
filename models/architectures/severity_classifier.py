"""
3-class severity classifier for psoriasis: Normal / Early Psoriasis / Psoriasis.

Takes the cropped lesion region (output of segmentation + postprocessing)
and outputs class probabilities. Backbone: MobileNetV2 (same lightweight
family already used for the skin-tone classifier).
"""

import torch
import torch.nn as nn
from torchvision.models import mobilenet_v2


class SeverityClassifier(nn.Module):
    def __init__(self, num_classes=3, pretrained=True, freeze_backbone=False):
        super().__init__()
        backbone = mobilenet_v2(weights="IMAGENET1K_V1" if pretrained else None)
        self.features = backbone.features

        if freeze_backbone:
            for param in self.features.parameters():
                param.requires_grad = False

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(0.3),
            nn.Linear(1280, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)  # raw logits - apply softmax for confidence %


if __name__ == "__main__":
    model = SeverityClassifier(num_classes=3)
    dummy = torch.randn(2, 3, 224, 224)
    out = model(dummy)
    print(f"Output shape: {out.shape}")  # expected: (2, 3)
    print(f"Confidence %: {torch.softmax(out, dim=1)}")
