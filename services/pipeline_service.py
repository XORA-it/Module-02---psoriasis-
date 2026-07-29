import cv2
import numpy as np

from services.preprocessing_service import preprocess_image
from services.skin_tone_classifier import classify_skin_tone
from services.postprocessing_service import clean_mask, overlay_mask
from services.severity_classifier_service import classify_severity
from models.architectures.attention_unet import AttentionUNet
import torch
import yaml

with open("config/config.yaml") as f:
    _cfg = yaml.safe_load(f)

_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
_model = AttentionUNet().to(_device)
_model.load_state_dict(
    torch.load("models/checkpoints/attention_unet_best.pth", map_location=_device)
)
_model.eval()

# NOTE: this threshold/color range is duplicated in scripts/augment_full.py
# (dataset curation uses the same check) - keep both in sync if it changes.
_SKIN_RATIO_THRESHOLD = 0.08


def _has_enough_skin(image_bgr, threshold=_SKIN_RATIO_THRESHOLD):
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 135, 85], dtype=np.uint8)
    upper = np.array([255, 180, 135], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    ratio = (mask > 0).sum() / mask.size
    return ratio >= threshold


def run_full_pipeline(file_storage):
    file_bytes = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    if not _has_enough_skin(image):
        raise ValueError(
            "Not a skin image: fewer than 8% of pixels look like skin. "
            "Please upload a clear photo of the affected skin area."
        )

    skin_tone_group = classify_skin_tone(image)
    preprocessed = preprocess_image(image, skin_tone_group)

    tensor = torch.from_numpy(preprocessed).permute(2, 0, 1).unsqueeze(0).float().to(_device)
    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.sigmoid(logits)

    raw_mask = probs.squeeze().cpu().numpy()
    clean = clean_mask(raw_mask)

    label, confidence = classify_severity(preprocessed, clean)

    # Lesion coverage - informational only, not used for classification
    lesion_pixels = int((clean > 127).sum())
    total_pixels = 256 * 256
    coverage = lesion_pixels / total_pixels * 100

    overlay_b64, original_b64 = overlay_mask(image, clean)

    return {
        "skin_tone_group": skin_tone_group,
        "label": label,
        "confidence": round(confidence, 2),
        "coverage_percent": round(coverage, 2),
        "mask_overlay_base64": overlay_b64,
        "original_image_base64": original_b64,
    }