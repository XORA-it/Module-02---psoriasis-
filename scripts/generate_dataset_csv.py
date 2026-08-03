import os
import csv
import random
import sys
from collections import Counter

import cv2

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from services.skin_tone_classifier import classify_skin_tone

RAW_DIR = "dataset/raw"
MASKS_DIR = "dataset/masks"
AUG_RAW_DIR = "dataset/augmented/raw"
AUG_MASKS_DIR = "dataset/augmented/masks"
SPLITS_DIR = "dataset/splits"

FOLDER_TO_LABEL = {
    "0_normal": "Normal",
    "1_early_psoriasis": "Early Psoriasis",
    "2_psoriasis": "Psoriasis",
}

TRAIN_RATIO, VAL_RATIO = 0.7, 0.15

# scripts/augment_full.py names every augmented file "<source_stem>_aug_*"
# or "<source_stem>_sim_*" - stripping at the first of these markers
# recovers which original image an augmented file was derived from.
AUG_MARKERS = ("_aug_", "_sim_")


def source_stem(stem):
    for marker in AUG_MARKERS:
        idx = stem.find(marker)
        if idx != -1:
            return stem[:idx]
    return stem


def collect_rows(raw_dir, masks_dir):
    """Scans <raw_dir>/<class>/ + <masks_dir>/<class>/ and returns matched
    rows (each tagged with its own file stem, for split bookkeeping)."""
    rows = []
    skipped_no_mask = []
    total_images = 0

    if not os.path.isdir(raw_dir):
        return rows, skipped_no_mask, total_images

    for class_folder in sorted(os.listdir(raw_dir)):
        class_path = os.path.join(raw_dir, class_folder)
        if not os.path.isdir(class_path):
            continue

        label = FOLDER_TO_LABEL.get(class_folder.lower())
        if label is None:
            continue

        mask_class_path = os.path.join(masks_dir, class_folder)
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
                "stem": stem,
                "image_path": image_path,
                "mask_path": mask_path,
                "skin_tone_group": skin_tone_group,
                "label": label,
            })

    return rows, skipped_no_mask, total_images


def main():
    orig_rows, orig_skipped, orig_total = collect_rows(RAW_DIR, MASKS_DIR)
    aug_rows, aug_skipped, aug_total = collect_rows(AUG_RAW_DIR, AUG_MASKS_DIR)

    print(f"dataset/raw:           matched {len(orig_rows)} / {orig_total} images")
    print(f"dataset/augmented/raw: matched {len(aug_rows)} / {aug_total} images")

    skipped_no_mask = orig_skipped + aug_skipped
    if skipped_no_mask:
        print(f"\n{len(skipped_no_mask)} images have NO matching mask - skipped:")
        for s in skipped_no_mask[:10]:
            print(f"  - {s}")

    if not orig_rows:
        print("\nNo original rows - nothing to write.")
        return

    # Split ORIGINAL images first, before any augmented data is added.
    # Augmented variants are near-duplicates of their source image (same
    # lesion, just flipped/rotated/recolored) - splitting the combined
    # pool would let near-duplicates of a val/test image leak into train,
    # inflating val/test accuracy without the model actually generalizing.
    random.seed(42)
    random.shuffle(orig_rows)

    n = len(orig_rows)
    n_train = max(1, int(n * TRAIN_RATIO))
    n_val = max(1, int(n * VAL_RATIO)) if n > 2 else 0

    splits = {
        "train": orig_rows[:n_train],
        "val": orig_rows[n_train:n_train + n_val],
        "test": orig_rows[n_train + n_val:],
    }

    stem_to_split = {}
    for split_name, split_rows in splits.items():
        for row in split_rows:
            stem_to_split[row["stem"]] = split_name

    # Augmented rows only ever join the split their source image belongs
    # to, and only train actually benefits from them.
    aug_dropped = 0
    aug_no_source = 0
    for row in aug_rows:
        src = source_stem(row["stem"])
        split_name = stem_to_split.get(src)
        if split_name is None:
            aug_no_source += 1
            continue
        if split_name != "train":
            aug_dropped += 1
            continue
        splits["train"].append(row)

    if aug_no_source:
        print(f"\n{aug_no_source} augmented images had no matching source in dataset/raw - skipped")
    print(f"{aug_dropped} augmented images derived from val/test sources were dropped "
          f"(prevents train/val/test leakage)")

    os.makedirs(SPLITS_DIR, exist_ok=True)
    print()
    for split_name, split_rows in splits.items():
        out_path = os.path.join(SPLITS_DIR, f"{split_name}.csv")
        with open(out_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["image_path", "mask_path", "skin_tone_group", "label"]
            )
            writer.writeheader()
            writer.writerows({k: v for k, v in row.items() if k != "stem"} for row in split_rows)
        print(f"{split_name}.csv: {len(split_rows)} rows")
        for label, count in Counter(r["label"] for r in split_rows).items():
            print(f"    {label}: {count}")


if __name__ == "__main__":
    main()
