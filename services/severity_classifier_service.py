"""
Severity classifier inference service - loads the trained checkpoint once
and exposes classify_severity() for the pipeline.

NOTE: this file loads the checkpoint at import time. Don't import it until
models/checkpoints/severity_classifier_best.pth exists (after Day 5 training).
"""

import cv2
import torch
import numpy as np
import yaml
from torchvision import transforms

from models.architectures.severity_classifier import SeverityClassifier
from config.constants import CLASS_NAMES

with open("config/config.yaml") as f:
    _cfg = yaml.safe_load(f)

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = SeverityClassifier(num_classes=len(CLASS_NAMES), pretrained=False).to(_device)
_model.load_state_dict(
    torch.load(f"{_cfg['paths']['checkpoints_dir']}/severity_classifier_best.pth", map_location=_device)
)
_model.eval()

_transform = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def classify_severity(preprocessed_image, clean_mask_img):
    """
    Crops the lesion region using clean_mask_img, then classifies severity.

    Args:
        preprocessed_image: numpy array (256, 256, 3), float32, 0-1
        clean_mask_img: uint8 binary mask (256, 256)
    Returns:
        (label: str, confidence: float) - confidence as a 0-100 percentage
    """
    image_uint8 = (preprocessed_image * 255).astype(np.uint8)
    masked = cv2.bitwise_and(image_uint8, image_uint8, mask=clean_mask_img)
    resized = cv2.resize(masked, (224, 224))

    tensor = _transform(resized).unsqueeze(0).to(_device)
    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze()

    pred_idx = probs.argmax().item()
    confidence = probs[pred_idx].item() * 100
    return CLASS_NAMES[pred_idx], confidence
