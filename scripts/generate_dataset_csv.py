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

# Raw photo counts per class (87/63/95) are all below this, so hitting it
# requires pulling augmented copies of held-out source photos into test
# too (grouped with their source - see below), not just raw originals.
TEST_TARGET_PER_CLASS = 100
# Never let the volume target eat more than this fraction of a class's
# original photos, so train/val still have enough real photos to learn from.
MAX_TEST_ORIGINAL_FRACTION = 0.5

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

    # Split ORIGINAL images first, before any augmented data is added, and
    # do it per-class (stratified) so every split has a predictable count
    # per label instead of whatever a global shuffle happens to produce.
    # Augmented variants are near-duplicates of their source image (same
    # lesion, just flipped/rotated/recolored) - splitting the combined
    # pool would let near-duplicates of a val/test image leak into train,
    # inflating val/test accuracy without the model actually generalizing.
    # So every original is assigned to exactly one split first, and an
    # augmented row only ever joins the split its source image is in.
    aug_by_source = {}
    for row in aug_rows:
        key = (row["label"], source_stem(row["stem"]))
        aug_by_source.setdefault(key, []).append(row)

    orig_by_label = {}
    for row in orig_rows:
        orig_by_label.setdefault(row["label"], []).append(row)

    splits = {"train": [], "val": [], "test": []}
    rng = random.Random(42)

    print()
    for label, class_rows in sorted(orig_by_label.items()):
        rng.shuffle(class_rows)
        n_class = len(class_rows)

        # Greedily pull originals into test (bringing their augmented
        # variants along) until the volume target is hit, capped so test
        # can't eat more than half the class's real photos.
        max_test_originals = max(1, int(n_class * MAX_TEST_ORIGINAL_FRACTION))
        test_originals = []
        test_total_images = 0
        i = 0
        while (i < n_class and i < max_test_originals
               and test_total_images < TEST_TARGET_PER_CLASS):
            row = class_rows[i]
            key = (label, row["stem"])
            test_originals.append(row)
            test_total_images += 1 + len(aug_by_source.get(key, []))
            i += 1

        remaining = class_rows[i:]
        n_val = max(1, int(round(n_class * VAL_RATIO))) if len(remaining) > 2 else 0
        n_val = min(n_val, max(0, len(remaining) - 1))
        val_originals = remaining[:n_val]
        train_originals = remaining[n_val:]

        for row in test_originals:
            splits["test"].append(row)
            splits["test"].extend(aug_by_source.get((label, row["stem"]), []))
        for row in val_originals:
            splits["val"].append(row)
        for row in train_originals:
            splits["train"].append(row)
            splits["train"].extend(aug_by_source.get((label, row["stem"]), []))

        print(f"{label:<20} originals={n_class:>4}  "
              f"-> test {len(test_originals):>3} photos ({test_total_images:>3} incl. augmented), "
              f"val {len(val_originals):>3} photos, "
              f"train {len(train_originals):>3} photos "
              f"({sum(1 + len(aug_by_source.get((label, r['stem']), [])) for r in train_originals):>4} incl. augmented)")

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
