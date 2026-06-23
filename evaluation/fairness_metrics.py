"""
Per-skin-tone fairness evaluation - breaks down IoU / Dice by Fitzpatrick
group (Light / Medium / Dark). This is the core empirical evidence for the
module's research novelty claim (texture-based detection is more
skin-tone-robust than color-based detection).

Expects the test CSV to include a `skin_tone_group` column.
"""

import os
import sys
import yaml
import torch
import pandas as pd
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architectures.attention_unet import AttentionUNet
from training.dataloaders import PsoriasisSegmentationDataset
from evaluation.evaluate_segmentation import compute_iou_dice


def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_csv = os.path.join(cfg["paths"]["splits_dir"], "test.csv")
    df = pd.read_csv(test_csv)

    model = AttentionUNet().to(device)
    ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "attention_unet_best.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    results = {group: {"iou": [], "dice": []} for group in cfg["skin_tone"]["groups"]}

    test_ds = PsoriasisSegmentationDataset(test_csv, image_size=cfg["image"]["input_size"])
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    with torch.no_grad():
        for idx, (images, masks) in enumerate(loader):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            iou, dice = compute_iou_dice(logits, masks)

            group = df.iloc[idx]["skin_tone_group"]
            if group in results:
                results[group]["iou"].append(iou)
                results[group]["dice"].append(dice)

    print(f"{'Skin tone':<10} {'N':<6} {'Mean IoU':<10} {'Mean Dice':<10}")
    for group, scores in results.items():
        n = len(scores["iou"])
        if n == 0:
            continue
        mean_iou = sum(scores["iou"]) / n
        mean_dice = sum(scores["dice"]) / n
        print(f"{group:<10} {n:<6} {mean_iou:<10.4f} {mean_dice:<10.4f}")


if __name__ == "__main__":
    main()
