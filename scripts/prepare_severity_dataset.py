"""
Builds the ImageFolder-format severity-classifier dataset
(dataset/processed/severity/<split>/<class_folder>/*.jpg) from
dataset/splits/{train,val,test}.csv, cropping each raw image to its
lesion-mask bounding box (with a margin). Normal images have blank
masks (no lesion), so they're kept uncropped.

Class folders are prefixed 0_/1_/2_, matching dataset/raw's convention,
so ImageFolder's alphabetical class ordering lines up with
config.constants.CLASS_NAMES - otherwise ImageFolder would sort
"Early Psoriasis" before "Normal" and silently scramble the label
indices that severity_classifier_service.py assumes.
"""

import csv
import os

import cv2
import numpy as np

SPLITS_DIR = "dataset/splits"
OUT_DIR = "dataset/processed/severity"
MARGIN_RATIO = 0.2
MIN_MARGIN_PX = 10

LABEL_TO_FOLDER = {
    "Normal": "0_Normal",
    "Early Psoriasis": "1_Early_Psoriasis",
    "Psoriasis": "2_Psoriasis",
}


def crop_to_mask(image, mask):
    ys, xs = np.where(mask > 127)
    if len(xs) == 0:
        return image  # blank mask (e.g. Normal) - no lesion to crop to

    x0, x1 = int(xs.min()), int(xs.max())
    y0, y1 = int(ys.min()), int(ys.max())

    mx = max(int((x1 - x0) * MARGIN_RATIO), MIN_MARGIN_PX)
    my = max(int((y1 - y0) * MARGIN_RATIO), MIN_MARGIN_PX)

    h, w = image.shape[:2]
    x0 = max(0, x0 - mx)
    y0 = max(0, y0 - my)
    x1 = min(w, x1 + mx)
    y1 = min(h, y1 + my)

    return image[y0:y1, x0:x1]


def process_split(split_name):
    csv_path = os.path.join(SPLITS_DIR, f"{split_name}.csv")
    if not os.path.exists(csv_path):
        print(f"skip {split_name}: {csv_path} not found")
        return

    count = 0
    with open(csv_path, newline="") as f:
        for row in csv.DictReader(f):
            image_path, mask_path, label = row["image_path"], row["mask_path"], row["label"]

            image = cv2.imread(image_path)
            mask = cv2.imread(mask_path, cv2.IMREAD_GRAYSCALE)
            if image is None or mask is None:
                print(f"WARNING: could not read {image_path} or {mask_path}, skipping")
                continue

            cropped = crop_to_mask(image, mask)

            folder = LABEL_TO_FOLDER[label]
            out_dir = os.path.join(OUT_DIR, split_name, folder)
            os.makedirs(out_dir, exist_ok=True)

            stem = os.path.splitext(os.path.basename(image_path))[0]
            out_path = os.path.join(out_dir, f"{stem}.jpg")
            cv2.imwrite(out_path, cropped)
            count += 1

    print(f"{split_name}: wrote {count} cropped images to {os.path.join(OUT_DIR, split_name)}")


def main():
    for split_name in ("train", "val", "test"):
        process_split(split_name)


if __name__ == "__main__":
    main()
