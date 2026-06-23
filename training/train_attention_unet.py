"""
Training script for the Attention U-Net segmentation model.

Run locally (VS Code, quick sanity check) or in Colab (full runs):
    python training/train_attention_unet.py
"""

import os
import sys
import yaml
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architectures.attention_unet import AttentionUNet
from models.losses import DiceBCELoss
from training.dataloaders import PsoriasisSegmentationDataset


def dice_score(logits, targets, threshold=0.5, smooth=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    intersection = (preds * targets).sum()
    return (2.0 * intersection + smooth) / (preds.sum() + targets.sum() + smooth)


def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_ds = PsoriasisSegmentationDataset(
        os.path.join(cfg["paths"]["splits_dir"], "train.csv"),
        image_size=cfg["image"]["input_size"],
    )
    val_ds = PsoriasisSegmentationDataset(
        os.path.join(cfg["paths"]["splits_dir"], "val.csv"),
        image_size=cfg["image"]["input_size"],
    )

    train_loader = DataLoader(
        train_ds, batch_size=cfg["training"]["batch_size"], shuffle=True, num_workers=2
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg["training"]["batch_size"], shuffle=False, num_workers=2
    )

    model = AttentionUNet().to(device)
    criterion = DiceBCELoss()
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=cfg["training"]["learning_rate"],
        weight_decay=cfg["training"]["weight_decay"],
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=5
    )
    writer = SummaryWriter(log_dir=os.path.join(cfg["paths"]["logs_dir"], "tensorboard"))

    best_dice = 0.0
    os.makedirs(cfg["paths"]["checkpoints_dir"], exist_ok=True)

    for epoch in range(cfg["training"]["num_epochs"]):
        model.train()
        train_loss = 0.0
        for images, masks in tqdm(train_loader, desc=f"Epoch {epoch+1} [train]"):
            images, masks = images.to(device), masks.to(device)
            optimizer.zero_grad()
            logits = model(images)
            loss = criterion(logits, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()

        model.eval()
        val_dice_total = 0.0
        with torch.no_grad():
            for images, masks in tqdm(val_loader, desc=f"Epoch {epoch+1} [val]"):
                images, masks = images.to(device), masks.to(device)
                logits = model(images)
                val_dice_total += dice_score(logits, masks).item()

        avg_train_loss = train_loss / len(train_loader)
        avg_val_dice = val_dice_total / len(val_loader)
        scheduler.step(avg_val_dice)

        writer.add_scalar("Loss/train", avg_train_loss, epoch)
        writer.add_scalar("Dice/val", avg_val_dice, epoch)
        print(f"Epoch {epoch+1}: train_loss={avg_train_loss:.4f}  val_dice={avg_val_dice:.4f}")

        if avg_val_dice > best_dice:
            best_dice = avg_val_dice
            ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "attention_unet_best.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> saved new best checkpoint (dice={best_dice:.4f})")

    writer.close()


if __name__ == "__main__":
    main()
