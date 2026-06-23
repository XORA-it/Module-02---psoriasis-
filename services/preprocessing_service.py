"""
Adaptive CLAHE preprocessing service, tuned per Fitzpatrick skin-tone group.

CLAHE (Contrast Limited Adaptive Histogram Equalization) boosts local
contrast in the L channel so silvery-white scaling becomes equally
visible regardless of skin tone, while a light Gaussian blur removes
sensor noise without destroying scale-edge texture.

Tuning rationale:
    Light skin  -> scales already higher-contrast against skin -> lighter CLAHE
    Medium skin -> moderate contrast boost
    Dark skin   -> scales blend more with surrounding skin -> stronger CLAHE
"""

import cv2
import numpy as np

IMAGE_SIZE = 256

# clipLimit, tileGridSize tuned per skin-tone group
_CLAHE_PARAMS = {
    "Light":  {"clip_limit": 2.0, "tile_grid_size": (8, 8)},
    "Medium": {"clip_limit": 3.0, "tile_grid_size": (8, 8)},
    "Dark":   {"clip_limit": 4.0, "tile_grid_size": (8, 8)},
}


def _apply_clahe(image_bgr, skin_tone_group):
    params = _CLAHE_PARAMS.get(skin_tone_group, _CLAHE_PARAMS["Medium"])

    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)

    clahe = cv2.createCLAHE(
        clipLimit=params["clip_limit"], tileGridSize=params["tile_grid_size"]
    )
    l_enhanced = clahe.apply(l_channel)

    enhanced_lab = cv2.merge((l_enhanced, a_channel, b_channel))
    return cv2.cvtColor(enhanced_lab, cv2.COLOR_LAB2BGR)


def preprocess_image(image, skin_tone_group):
    """
    Args:
        image: BGR numpy array
        skin_tone_group: str, one of "Light", "Medium", "Dark"
    Returns:
        numpy array (256, 256, 3), float32, 0-1 range: resized, normalized,
        denoised image ready for the Attention U-Net
    """
    enhanced = _apply_clahe(image, skin_tone_group)

    # light denoise - keeps scale edges, removes sensor noise
    denoised = cv2.GaussianBlur(enhanced, (3, 3), sigmaX=0.5)

    resized = cv2.resize(denoised, (IMAGE_SIZE, IMAGE_SIZE))
    rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)

    return rgb.astype(np.float32) / 255.0


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        img = cv2.imread(sys.argv[1])
    else:
        img = np.full((300, 300, 3), 120, dtype=np.uint8)
    out = preprocess_image(img, "Medium")
    print("Output shape:", out.shape, "dtype:", out.dtype, "range:", out.min(), out.max())
