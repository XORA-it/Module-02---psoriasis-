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

FOLDER_TO_LABEL = {
    "0_normal": "Normal",
    "1_early_psoriasis": "Early Psoriasis",
    "2_psoriasis": "Psoriasis",
}

TRAIN_RATIO, VAL_RATIO = 0.7, 0.15


def main():
    rows = []
    skipped_no_mask = []
    total_images = 0

    for class_folder in sorted(os.listdir(RAW_DIR)):
        class_path = os.path.join(RAW_DIR, class_folder)
        if not os.path.isdir(class_path):
            continue

        label = FOLDER_TO_LABEL.get(class_folder.lower())
        if label is None:
            continue

        mask_class_path = os.path.join(MASKS_DIR, class_folder)
        image_files = sorted(
            f for f in os.listdir(class_path)
            if f.lower().endswith((".jpg", ".jpeg", ".png"))
        )
        total_images += len(image_files)

        for fname in image_files:
            image_path = os.path.join(class_path, fname)
            stem = os.path.splitext(fname)[0]
            mask_path = os.path.join(mask_class_path, stem + ".png")

            if not os.path.exists(mask_path):
                skipped_no_mask.append(image_path)
                continue

            image = cv2.imread(image_path)
            if image is None:
                print(f"WARNING: could not read {image_path}, skipping")
                continue

            skin_tone_group = classify_skin_tone(image)

            rows.append({
                "image_path": image_path,
                "mask_path": mask_path,
                "skin_tone_group": skin_tone_group,
                "label": label,
            })

    print(f"Matched {len(rows)} image+mask pairs out of {total_images} images found.")

    if skipped_no_mask:
        print(f"\n{len(skipped_no_mask)} images have NO matching mask - skipped:")
        for s in skipped_no_mask[:10]:
            print(f"  - {s}")

    if not rows:
        print("\nNo matched rows - nothing to write.")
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
    from collections import Counter
    for split_name, split_rows in splits.items():
        out_path = os.path.join(SPLITS_DIR, f"{split_name}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["image_path", "mask_path", "skin_tone_group", "label"]
            )
            writer.writeheader()
            writer.writerows(split_rows)
        print(f"{split_name}.csv: {len(split_rows)} rows")
        for label, count in Counter(r["label"] for r in split_rows).items():
            print(f"    {label}: {count}")


if __name__ == "__main__":
    main()