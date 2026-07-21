import cv2
import numpy as np

from services.preprocessing_service import preprocess_image
from services.skin_tone_classifier import classify_skin_tone
from services.postprocessing_service import clean_mask, overlay_mask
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


def run_full_pipeline(file_storage):
    file_bytes = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    skin_tone_group = classify_skin_tone(image)
    preprocessed = preprocess_image(image, skin_tone_group)

    tensor = torch.from_numpy(preprocessed).permute(2, 0, 1).unsqueeze(0).float().to(_device)
    with torch.no_grad():
        logits = _model(tensor)
        probs = torch.sigmoid(logits)

    raw_mask = probs.squeeze().cpu().numpy()
    clean = clean_mask(raw_mask)

    # Coverage-based severity
    lesion_pixels = int((clean > 127).sum())
    total_pixels = 256 * 256
    coverage = lesion_pixels / total_pixels * 100

    if coverage < 2:
        label = "Normal"
        confidence = round(100 - coverage * 10, 2)
    elif coverage < 15:
        label = "Early Psoriasis"
        confidence = round(50 + coverage * 2, 2)
    else:
        label = "Psoriasis"
        confidence = round(min(95, 60 + coverage), 2)

    overlay_b64, original_b64 = overlay_mask(image, clean)

    return {
        "skin_tone_group": skin_tone_group,
        "label": label,
        "confidence": confidence,
        "coverage_percent": round(coverage, 2),
        "mask_overlay_base64": overlay_b64,
        "original_image_base64": original_b64,
    }