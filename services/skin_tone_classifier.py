"""
Skin-tone classification service using the Individual Typology Angle (ITA).

ITA is a deterministic, dermatology-validated measure used to approximate
Fitzpatrick skin type from image color statistics (CIE L*a*b* color space)
- no training data or model required. This avoids introducing an extra
source of model uncertainty into the fairness evaluation pipeline.

Reference: ITA-based skin-tone estimation is used in dermatology AI
fairness literature (e.g. Daneshjou et al., "Disparities in dermatology
AI performance on a diverse, curated clinical image set," Science
Advances, 2022).

    ITA = arctan((L* - 50) / b*) * (180 / pi)

Thresholds (mapped to this project's 3 groups):
    ITA > 41      -> Light   (Fitzpatrick I-II)
    19 < ITA <= 41 -> Medium  (Fitzpatrick III-IV)
    ITA <= 19     -> Dark    (Fitzpatrick V-VI)
"""

import cv2
import numpy as np


def _get_skin_mask(image_bgr):
    """
    Rough skin-pixel mask in YCrCb space, used to sample skin color while
    excluding the lesion area / background as much as possible.
    """
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 135, 85], dtype=np.uint8)
    upper = np.array([255, 180, 135], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    return mask


def _compute_ita(image_bgr, mask=None):
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)  # OpenCV L: 0-255 -> 0-100
    b = lab[:, :, 2] - 128.0            # OpenCV b: 0-255, 128 = neutral

    if mask is not None and mask.any():
        L_vals = L[mask > 0]
        b_vals = b[mask > 0]
    else:
        # fall back to the whole image if the skin mask found nothing
        L_vals = L.flatten()
        b_vals = b.flatten()

    b_vals = np.where(np.abs(b_vals) < 1e-3, 1e-3, b_vals)  # avoid div-by-zero
    ita_per_pixel = np.degrees(np.arctan((L_vals - 50.0) / b_vals))
    return float(np.median(ita_per_pixel))


def classify_skin_tone(image):
    """
    Args:
        image: BGR numpy array (as read by cv2.imread)
    Returns:
        str: one of "Light", "Medium", "Dark"
    """
    mask = _get_skin_mask(image)
    ita = _compute_ita(image, mask)

    if ita > 41:
        return "Light"
    elif ita > 19:
        return "Medium"
    else:
        return "Dark"


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    else:
        # quick synthetic check - mid-tone gray patch
        img = np.full((100, 100, 3), (140, 130, 160), dtype=np.uint8)
    print("Skin tone group:", classify_skin_tone(img))
