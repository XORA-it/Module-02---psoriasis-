"""
Mask cleanup (pipeline stage 6) and overlay generation (stage 8).
"""

import base64
import cv2
import numpy as np


def clean_mask(raw_mask, threshold=0.5, min_blob_size=50):
    """
    Args:
        raw_mask: numpy array (H, W), float probabilities 0-1
    Returns:
        numpy array (H, W), uint8 binary mask (0 or 255), noise removed
    """
    binary = (raw_mask > threshold).astype(np.uint8) * 255

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    clean = np.zeros_like(binary)
    for label_id in range(1, num_labels):
        if stats[label_id, cv2.CC_STAT_AREA] >= min_blob_size:
            clean[labels == label_id] = 255

    kernel = np.ones((5, 5), np.uint8)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)
    return clean


def overlay_mask(original_image, clean_mask_img, color=(0, 0, 255), alpha=0.4):
    """
    Args:
        original_image: BGR numpy array, original size
        clean_mask_img: uint8 binary mask (256x256) - resized to match original
    Returns:
        (overlay_base64, original_base64): tuple of base64-encoded PNG strings
    """
    mask_resized = cv2.resize(
        clean_mask_img, (original_image.shape[1], original_image.shape[0])
    )

    colored_mask = np.zeros_like(original_image)
    colored_mask[mask_resized > 127] = color
    overlay = cv2.addWeighted(original_image, 1 - alpha, colored_mask, alpha, 0)

    def to_base64(img):
        _, buffer = cv2.imencode(".png", img)
        return base64.b64encode(buffer).decode("utf-8")

    return to_base64(overlay), to_base64(original_image)
