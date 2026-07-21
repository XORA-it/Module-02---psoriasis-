import cv2
import numpy as np
import os

RAW_DIR = "dataset/raw/0_Normal"
MASKS_DIR = "dataset/masks/0_Normal"

def main():
    if not os.path.isdir(RAW_DIR):
        print(f"'{RAW_DIR}' not found - add your Normal images there first.")
        return

    os.makedirs(MASKS_DIR, exist_ok=True)
    count = 0

    for fname in sorted(os.listdir(RAW_DIR)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue

        image_path = os.path.join(RAW_DIR, fname)
        image = cv2.imread(image_path)
        if image is None:
            print(f"WARNING: could not read {image_path}, skipping")
            continue

        h, w = image.shape[:2]
        blank_mask = np.zeros((h, w), dtype=np.uint8)

        stem = os.path.splitext(fname)[0]
        mask_path = os.path.join(MASKS_DIR, stem + ".png")
        cv2.imwrite(mask_path, blank_mask)
        print(f"Generated blank mask: {stem}.png")
        count += 1

    print(f"Done! {count} blank masks in {MASKS_DIR}")

if __name__ == "__main__":
    main()