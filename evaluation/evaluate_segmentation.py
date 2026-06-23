"""
Evaluate a trained Attention U-Net checkpoint on the test split.
Reports IoU and Dice score.
"""

import os
import sys
import yaml
import torch
from torch.utils.data import DataLoader

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architectures.attention_unet import AttentionUNet
from training.dataloaders import PsoriasisSegmentationDataset


def compute_iou_dice(logits, targets, threshold=0.5, smooth=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()

    intersection = (preds * targets).sum()
    union = preds.sum() + targets.sum() - intersection

    dice = (2.0 * intersection + smooth) / (preds.sum() + targets.sum() + smooth)
    iou = (intersection + smooth) / (union + smooth)
    return iou.item(), dice.item()


def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    test_ds = PsoriasisSegmentationDataset(
        os.path.join(cfg["paths"]["splits_dir"], "test.csv"),
        image_size=cfg["image"]["input_size"],
    )
    test_loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    model = AttentionUNet().to(device)
    ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "attention_unet_best.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    ious, dices = [], []
    with torch.no_grad():
        for images, masks in test_loader:
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            iou, dice = compute_iou_dice(logits, masks)
            ious.append(iou)
            dices.append(dice)

    print(f"Test set size: {len(test_ds)}")
    print(f"Mean IoU:  {sum(ious) / len(ious):.4f}")
    print(f"Mean Dice: {sum(dices) / len(dices):.4f}")


if __name__ == "__main__":
    main()
