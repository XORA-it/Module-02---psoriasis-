"""
Full augmentation pipeline for the severity-classifier dataset.

Reads dataset/raw/<class>/ + dataset/masks/<class>/, applies paired
geometric augmentation (image and mask always get the identical
spatial transform - same matrix/map for both) plus skin-tone
simulation, and writes results to dataset/augmented/raw/<class>/ and
dataset/augmented/masks/<class>/.

Skin-tone simulation (balancing):
    Every source image is ITA-classified (services.skin_tone_classifier,
    the same measure used for the dataset CSV and fairness eval) into
    Light/Medium/Dark, then simulated into the *other two* groups it
    doesn't already belong to - so a mostly-Dark class stops getting
    darker with every augmentation pass and instead grows its Light/
    Medium representation, and vice versa. This applies to all three
    classes (including Normal) so tone fairness isn't limited to the
    disease classes. The L*-channel shift needed to land in a target
    group is solved per-image from that image's own measured L/b
    (see simulate_target_tone), not a flat multiplier guessed once for
    a "typical" light-skin source - a flat factor calibrated on light
    skin overshoots when applied to an already-dark image.

GEOMETRIC_MULTIPLIER is set per class so that, combined with the (now
class-uniform) 2 tone-sims x2 (sim + its hflip) = 4 tone images/photo,
total post-augmentation volume per class ends up roughly balanced
across classes instead of the disease classes drowning out Normal.

Images with too few skin pixels (< 8%, the same YCrCb check used to
reject non-skin uploads in services/pipeline_service.py) are skipped
entirely as augmentation sources - the original stays untouched in
dataset/raw/ (still picked up by generate_dataset_csv.py as-is), it
just isn't multiplied into several more bad photos.

Re-running this script clears and rebuilds dataset/augmented/ from
scratch, so it always matches the current dataset/raw/.
"""

import os
import shutil
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.skin_tone_classifier import _get_skin_mask, classify_skin_tone

RAW_DIR = "dataset/raw"
MASKS_DIR = "dataset/masks"
OUT_RAW_DIR = "dataset/augmented/raw"
OUT_MASKS_DIR = "dataset/augmented/masks"

# keep in sync with services/pipeline_service.py's _SKIN_RATIO_THRESHOLD
SKIN_RATIO_THRESHOLD = 0.08

# Rebalanced so raw_count * (1 + multiplier + 4 tone-sims) lands in a
# similar ballpark for every class (raw counts: Normal 87, Early 74,
# Psoriasis 104 usable) - previously Normal had no tone-sim boost at
# all and ended up with a third of Psoriasis's augmented volume.
GEOMETRIC_MULTIPLIER = {
    "0_Normal": 3,
    "1_Early_Psoriasis": 4,
    "2_Psoriasis": 2,
}

SKIN_TONE_GROUPS = ("Light", "Medium", "Dark")
# Target ITA (degrees) used as the "center" of each bucket when solving
# for the L* shift - matches the thresholds in skin_tone_classifier.py
# (Light > 41, 19 < Medium <= 41, Dark <= 19).
TARGET_ITA_DEG = {"Light": 55.0, "Medium": 30.0, "Dark": 5.0}

SEED = 42


def has_enough_skin(image_bgr, threshold=SKIN_RATIO_THRESHOLD):
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([0, 135, 85], dtype=np.uint8)
    upper = np.array([255, 180, 135], dtype=np.uint8)
    mask = cv2.inRange(ycrcb, lower, upper)
    ratio = (mask > 0).sum() / mask.size
    return ratio >= threshold


# ---- geometric transforms: each takes (image, mask, rng) -> (image, mask) ----
# mask always gets the identical spatial transform as image (same warp
# matrix / remap field), using INTER_NEAREST + BORDER_CONSTANT=0 so it
# stays a clean binary mask instead of picking up interpolation artifacts.

def t_hflip(image, mask, rng):
    return cv2.flip(image, 1), cv2.flip(mask, 1)


def t_vflip(image, mask, rng):
    return cv2.flip(image, 0), cv2.flip(mask, 0)


def _rotate_full_canvas(image, mask, angle):
    h, w = image.shape[:2]
    cx, cy = w / 2, h / 2
    M = cv2.getRotationMatrix2D((cx, cy), angle, 1.0)
    cos, sin = abs(M[0, 0]), abs(M[0, 1])
    nw = int((h * sin) + (w * cos))
    nh = int((h * cos) + (w * sin))
    M[0, 2] += (nw / 2) - cx
    M[1, 2] += (nh / 2) - cy
    warped_image = cv2.warpAffine(image, M, (nw, nh), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
    warped_mask = cv2.warpAffine(mask, M, (nw, nh), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped_image, warped_mask


def t_rot90(image, mask, rng):
    return _rotate_full_canvas(image, mask, 90)


def t_rotm90(image, mask, rng):
    return _rotate_full_canvas(image, mask, -90)


def t_rot180(image, mask, rng):
    return _rotate_full_canvas(image, mask, 180)


def t_elastic(image, mask, rng, alpha=34, sigma=4):
    shape = image.shape[:2]
    dx = cv2.GaussianBlur((rng.rand(*shape).astype(np.float32) * 2 - 1), (0, 0), sigma) * alpha
    dy = cv2.GaussianBlur((rng.rand(*shape).astype(np.float32) * 2 - 1), (0, 0), sigma) * alpha
    x, y = np.meshgrid(np.arange(shape[1]), np.arange(shape[0]))
    map_x = (x + dx).astype(np.float32)
    map_y = (y + dy).astype(np.float32)
    warped_image = cv2.remap(image, map_x, map_y, interpolation=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_REFLECT_101)
    warped_mask = cv2.remap(mask, map_x, map_y, interpolation=cv2.INTER_NEAREST,
                             borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped_image, warped_mask


def t_shift_scale_rotate(image, mask, rng):
    h, w = image.shape[:2]
    angle = rng.uniform(-25, 25)
    scale = rng.uniform(0.9, 1.1)
    tx = rng.uniform(-0.05, 0.05) * w
    ty = rng.uniform(-0.05, 0.05) * h
    M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, scale)
    M[0, 2] += tx
    M[1, 2] += ty
    warped_image = cv2.warpAffine(image, M, (w, h), flags=cv2.INTER_LINEAR,
                                   borderMode=cv2.BORDER_REFLECT_101)
    warped_mask = cv2.warpAffine(mask, M, (w, h), flags=cv2.INTER_NEAREST,
                                  borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return warped_image, warped_mask


def t_blur_contrast(image, mask, rng):
    ksize = int(rng.choice([3, 5]))
    blurred = cv2.GaussianBlur(image, (ksize, ksize), 0)
    contrast = rng.uniform(0.85, 1.25)
    adjusted = cv2.convertScaleAbs(blurred, alpha=contrast, beta=0)
    return adjusted, mask.copy()  # color-only op - mask geometry is unchanged


GEOMETRIC_TRANSFORMS = [
    ("hflip", t_hflip),
    ("vflip", t_vflip),
    ("rot90", t_rot90),
    ("rotm90", t_rotm90),
    ("rot180", t_rot180),
    ("elastic", t_elastic),
    ("shiftscalerot", t_shift_scale_rotate),
    ("blurcontrast", t_blur_contrast),
]


def simulate_target_tone(image_bgr, target_group):
    """Shifts image_bgr's L* channel so its measured ITA lands near
    TARGET_ITA_DEG[target_group], solved from this image's own skin-pixel
    L/b statistics (not a flat factor tuned on a different source tone -
    that overshoots/undershoots depending on how far the source already
    is from the target)."""
    mask = _get_skin_mask(image_bgr)
    lab = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    L = lab[:, :, 0] * (100.0 / 255.0)
    b = lab[:, :, 2] - 128.0

    if mask is not None and mask.any():
        L_med = float(np.median(L[mask > 0]))
        b_med = float(np.median(b[mask > 0]))
    else:
        L_med = float(np.median(L))
        b_med = float(np.median(b))
    b_med = b_med if abs(b_med) > 1e-3 else 1e-3

    target_L = 50.0 + b_med * np.tan(np.radians(TARGET_ITA_DEG[target_group]))
    target_L = float(np.clip(target_L, 5.0, 95.0))
    factor = target_L / max(L_med, 1e-3)
    factor = float(np.clip(factor, 0.30, 3.2))  # keep the shift visually plausible

    l, a, b_ch = cv2.split(lab)
    l = np.clip(l * factor, 0, 255)
    lab_out = cv2.merge([l, a, b_ch]).astype(np.uint8)
    return cv2.cvtColor(lab_out, cv2.COLOR_LAB2BGR)


def save_pair(image, mask, out_raw_dir, out_masks_dir, name):
    cv2.imwrite(os.path.join(out_raw_dir, f"{name}.jpg"), image)
    cv2.imwrite(os.path.join(out_masks_dir, f"{name}.png"), mask)


def process_class(class_folder, rng, stats):
    class_raw_dir = os.path.join(RAW_DIR, class_folder)
    class_masks_dir = os.path.join(MASKS_DIR, class_folder)
    out_raw_dir = os.path.join(OUT_RAW_DIR, class_folder)
    out_masks_dir = os.path.join(OUT_MASKS_DIR, class_folder)
    os.makedirs(out_raw_dir, exist_ok=True)
    os.makedirs(out_masks_dir, exist_ok=True)

    multiplier = GEOMETRIC_MULTIPLIER[class_folder]

    image_files = sorted(
        f for f in os.listdir(class_raw_dir)
        if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )
    stats["found"] = len(image_files)

    for fname in image_files:
        image_path = os.path.join(class_raw_dir, fname)
        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(class_masks_dir, stem + ".png")

        image = cv2.imread(image_path)
        if image is None:
            print(f"WARNING: could not read {image_path}, skipping")
            continue
        if not os.path.exists(mask_path):
            print(f"WARNING: no mask for {image_path}, skipping")
            continue
        mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)

        if not has_enough_skin(image):
            print(f"SKIP (non-skin): {fname}")
            stats["skipped"] += 1
            continue

        indices = rng.choice(len(GEOMETRIC_TRANSFORMS), size=multiplier, replace=False)
        for idx in indices:
            name, fn = GEOMETRIC_TRANSFORMS[idx]
            aug_image, aug_mask = fn(image, mask, rng)
            save_pair(aug_image, aug_mask, out_raw_dir, out_masks_dir, f"{stem}_aug_{name}")
            stats["geometric"] += 1

        native_group = classify_skin_tone(image)
        for target_group in SKIN_TONE_GROUPS:
            if target_group == native_group:
                continue
            sim = simulate_target_tone(image, target_group)
            tag = target_group.lower()
            # flipped sims must flip the mask too, or the lesion location
            # in the mask no longer matches the (mirrored) image content
            save_pair(sim, mask.copy(), out_raw_dir, out_masks_dir, f"{stem}_sim_{tag}")
            save_pair(cv2.flip(sim, 1), cv2.flip(mask, 1),
                      out_raw_dir, out_masks_dir, f"{stem}_sim_{tag}_flip")
            stats["sim"] += 2


def main():
    for d in (OUT_RAW_DIR, OUT_MASKS_DIR):
        if os.path.exists(d):
            shutil.rmtree(d)
        os.makedirs(d, exist_ok=True)

    rng = np.random.RandomState(SEED)

    class_folders = sorted(
        d for d in os.listdir(RAW_DIR)
        if os.path.isdir(os.path.join(RAW_DIR, d)) and d in GEOMETRIC_MULTIPLIER
    )

    print(f"{'class':<20}{'found':>8}{'skipped':>10}{'geometric':>12}{'sim':>8}{'total_aug':>12}")
    grand_found = grand_skipped = grand_geo = grand_sim = 0
    for class_folder in class_folders:
        stats = {"found": 0, "skipped": 0, "geometric": 0, "sim": 0}
        process_class(class_folder, rng, stats)
        total_aug = stats["geometric"] + stats["sim"]
        print(f"{class_folder:<20}{stats['found']:>8}{stats['skipped']:>10}"
              f"{stats['geometric']:>12}{stats['sim']:>8}{total_aug:>12}")
        grand_found += stats["found"]
        grand_skipped += stats["skipped"]
        grand_geo += stats["geometric"]
        grand_sim += stats["sim"]

    grand_total_aug = grand_geo + grand_sim
    print(f"\nTotal originals found: {grand_found} (skipped as non-skin: {grand_skipped})")
    print(f"Total augmented images written: {grand_total_aug} "
          f"(geometric: {grand_geo}, skin-tone sim: {grand_sim})")


if __name__ == "__main__":
    main()
