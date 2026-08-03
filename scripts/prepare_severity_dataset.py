"""
Builds the ImageFolder-format severity-classifier dataset
(dataset/processed/severity/<split>/<class_folder>/*.jpg) from
dataset/splits/{train,val,test}.csv.

Each training image is built with the *same* transform
classify_severity() applies at inference time: skin-tone-adaptive CLAHE
preprocessing (preprocess_image), then the lesion mask applied to zero
out the background (no cropping - the lesion keeps its original scale
within the frame), then resized to 224x224. Training on a different
transform (e.g. cropping tightly to the lesion's bounding box) would
throw away the size/extent cue that separates Early Psoriasis from
Psoriasis and feed the model inputs shaped nothing like what it sees
at inference, so it must match exactly.

Class folders are prefixed 0_/1_/2_, matching dataset/raw's convention,
so ImageFolder's alphabetical class ordering lines up with
config.constants.CLASS_NAMES - otherwise ImageFolder would sort
"Early Psoriasis" before "Normal" and silently scramble the label
indices that severity_classifier_service.py assumes.
"""

import csv
import os
import sys

import cv2
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from services.preprocessing_service import preprocess_image
from services.postprocessing_service import clean_mask

SPLITS_DIR = "dataset/splits"
OUT_DIR = "dataset/processed/severity"
TARGET_SIZE = 224

LABEL_TO_FOLDER = {
    "Normal": "0_Normal",
    "Early Psoriasis": "1_Early_Psoriasis",
    "Psoriasis": "2_Psoriasis",
}


def build_training_image(image_bgr, mask_gray, skin_tone_group):
    """Mirrors preprocess_image() -> clean_mask() -> classify_severity()'s
    masking step, so training inputs match inference inputs exactly."""
    preprocessed = preprocess_image(image_bgr, skin_tone_group)  # (256,256,3) RGB float 0-1

    mask_resized = cv2.resize(mask_gray, (preprocessed.shape[1], preprocessed.shape[0]))
    mask_clean = clean_mask(mask_resized.astype(np.float32) / 255.0)

    image_uint8 = (preprocessed * 255).astype(np.uint8)  # RGB, like classify_severity does
    masked = cv2.bitwise_and(image_uint8, image_uint8, mask=mask_clean)
    return cv2.resize(masked, (TARGET_SIZE, TARGET_SIZE))  # still RGB


def process_split(split_name):
    csv_path = os.path.join(SPLITS_DIR, f"{split_name}.csv")
    if not os.path.exists(csv_path):
        print(f"skip {split_name}: {csv_path} not found")
        return

    count = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            image_path = row["image_path"]
            mask_path = row["mask_path"]
            label = row["label"]
            skin_tone_group = row["skin_tone_group"]

            image = cv2.imread(image_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                print(f"WARNING: could not read {image_path} or {mask_path}, skipping")
                continue

            rgb_crop = build_training_image(image, mask, skin_tone_group)

            folder = LABEL_TO_FOLDER[label]
            out_dir = os.path.join(OUT_DIR, split_name, folder)
            os.makedirs(out_dir, exist_ok=True)

            stem = os.path.splitext(os.path.basename(image_path))[0]
            out_path = os.path.join(out_dir, f"{stem}.jpg")
            # rgb_crop is RGB (like classify_severity works with) - cv2.imwrite
            # expects BGR, so convert or the saved JPEG's colors get swapped.
            cv2.imwrite(out_path, cv2.cvtColor(rgb_crop, cv2.COLOR_RGB2BGR))
            count += 1

    print(f"{split_name}: wrote {count} images to {os.path.join(OUT_DIR, split_name)}")


def main():
    for split_name in ("train", "val", "test"):
        process_split(split_name)


if __name__ == "__main__":
    main()
