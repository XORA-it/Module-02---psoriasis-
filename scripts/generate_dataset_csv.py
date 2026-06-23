"""
Scans dataset/raw/ and dataset/masks/, matches each image to its mask by
filename, runs the ITA-based skin-tone classifier on every image, and
writes train/val/test CSV splits automatically.

BEFORE RUNNING - get your folders into this shape:
    dataset/raw/normal_001.jpg        <- your collected + curated images
    dataset/raw/early_001.jpg            (filename prefix tells this script
    dataset/raw/psoriasis_001.jpg         the severity label - see below)
    dataset/masks/normal_001.png      <- CVAT-exported masks, same filename
    dataset/masks/early_001.png          as the image but with .png
    dataset/masks/psoriasis_001.png

Severity label is inferred from the filename prefix (normal_ / early_ /
psoriasis_). Rename your files with these prefixes as you curate them -
much faster than typing labels into a spreadsheet by hand.

Run from the project root:
    python scripts/generate_dataset_csv.py
"""

import os
import csv
import random
import sys

import cv2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.skin_tone_classifier import classify_skin_tone

RAW_DIR = "dataset/raw"
MASKS_DIR = "dataset/masks"
SPLITS_DIR = "dataset/splits"

LABEL_PREFIXES = {
    "normal": "Normal",
    "early": "Early Psoriasis",
    "psoriasis": "Psoriasis",
}

TRAIN_RATIO, VAL_RATIO = 0.7, 0.15  # remaining 0.15 goes to test


def infer_label(filename):
    name = filename.lower()
    for prefix, label in LABEL_PREFIXES.items():
        if name.startswith(prefix):
            return label
    return "UNKNOWN"


def main():
    rows = []
    skipped_no_mask = []

    image_files = sorted(
        f for f in os.listdir(RAW_DIR) if f.lower().endswith((".jpg", ".jpeg", ".png"))
    )

    for fname in image_files:
        image_path = os.path.join(RAW_DIR, fname)
        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(MASKS_DIR, stem + ".png")

        if not os.path.exists(mask_path):
            skipped_no_mask.append(fname)
            continue

        image = cv2.imread(image_path)
        if image is None:
            print(f"  WARNING: could not read {image_path}, skipping")
            continue

        skin_tone_group = classify_skin_tone(image)
        label = infer_label(fname)

        rows.append({
            "image_path": image_path,
            "mask_path": mask_path,
            "skin_tone_group": skin_tone_group,
            "label": label,
        })

    print(f"Matched {len(rows)} image+mask pairs out of {len(image_files)} images found.")

    if skipped_no_mask:
        print(f"\n{len(skipped_no_mask)} images have NO matching mask in dataset/masks/ - skipped:")
        for s in skipped_no_mask[:10]:
            print(f"  - {s}")
        if len(skipped_no_mask) > 10:
            print(f"  ... and {len(skipped_no_mask) - 10} more")

    unknown = [r for r in rows if r["label"] == "UNKNOWN"]
    if unknown:
        print(f"\n{len(unknown)} images have an UNKNOWN label.")
        print("Rename them with a normal_ / early_ / psoriasis_ filename prefix,")
        print("or edit LABEL_PREFIXES in this script, then re-run.")

    if not rows:
        print("\nNo matched rows - nothing to write. Add images+masks and re-run.")
        return

    random.seed(42)
    random.shuffle(rows)

    n = len(rows)
    n_train = max(1, int(n * TRAIN_RATIO))
    n_val = max(1, int(n * VAL_RATIO)) if n > 2 else 0

    splits = {
        "train": rows[:n_train],
        "val": rows[n_train:n_train + n_val],
        "test": rows[n_train + n_val:],
    }

    os.makedirs(SPLITS_DIR, exist_ok=True)
    print()
    for split_name, split_rows in splits.items():
        out_path = os.path.join(SPLITS_DIR, f"{split_name}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["image_path", "mask_path", "skin_tone_group", "label"]
            )
            writer.writeheader()
            writer.writerows(split_rows)
        print(f"{split_name}.csv: {len(split_rows)} rows -> {out_path}")


if __name__ == "__main__":
    main()
