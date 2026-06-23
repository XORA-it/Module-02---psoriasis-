"""
PyTorch Dataset for psoriasis image + mask pairs.

Expects a CSV with columns: image_path, mask_path, skin_tone_group, label
(see dataset/splits/train.csv / val.csv / test.csv)
"""

import cv2
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


class PsoriasisSegmentationDataset(Dataset):
    def __init__(self, csv_path, image_size=256, transform=None):
        self.df = pd.read_csv(csv_path)
        self.image_size = image_size
        self.transform = transform

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]

        image = cv2.imread(row["image_path"])
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = cv2.resize(image, (self.image_size, self.image_size))

        mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        mask = cv2.resize(mask, (self.image_size, self.image_size))
        mask = (mask > 127).astype(np.float32)

        if self.transform:
            augmented = self.transform(image=image, mask=mask)
            image, mask = augmented["image"], augmented["mask"]
        else:
            image = image.astype(np.float32) / 255.0
            image = torch.from_numpy(image).permute(2, 0, 1)
            mask = torch.from_numpy(mask).unsqueeze(0)

        return image, mask


# TODO (Day 1): wire this up with your already-completed adaptive CLAHE
# preprocessing and LAB-based skin-tone augmentation (pass as `transform`,
# e.g. an albumentations.Compose pipeline).
