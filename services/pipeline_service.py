"""
Full inference pipeline orchestrator - wires together every stage from the
9-stage pipeline: preprocessing -> skin-tone classify -> segmentation ->
postprocessing -> severity classification -> response.

TODO (Day 6): once attention_unet_best.pth and severity_classifier_best.pth
are trained, this will work end-to-end without changes.
"""

import cv2
import numpy as np

from services.preprocessing_service import preprocess_image
from services.skin_tone_classifier import classify_skin_tone
from services.segmentation_service import segment_lesion
from services.postprocessing_service import clean_mask, overlay_mask
from services.severity_classifier_service import classify_severity


def run_full_pipeline(file_storage):
    file_bytes = np.frombuffer(file_storage.read(), np.uint8)
    image = cv2.imdecode(file_bytes, cv2.IMREAD_COLOR)

    skin_tone_group = classify_skin_tone(image)
    preprocessed = preprocess_image(image, skin_tone_group)

    raw_mask = segment_lesion(preprocessed)
    clean = clean_mask(raw_mask)

    label, confidence = classify_severity(preprocessed, clean)
    overlay_b64, original_b64 = overlay_mask(image, clean)

    return {
        "skin_tone_group": skin_tone_group,
        "label": label,
        "confidence": round(confidence, 2),
        "mask_overlay_base64": overlay_b64,
        "original_image_base64": original_b64,
    }
