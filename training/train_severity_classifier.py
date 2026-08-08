"""
Training script for the 3-class severity classifier
(Normal / Early Psoriasis / Psoriasis).

Expects cropped lesion-region images organized as:
    dataset/processed/severity/train/<class_name>/*.jpg
    dataset/processed/severity/val/<class_name>/*.jpg
(uses torchvision.datasets.ImageFolder - folder name = class label)
"""

import os
import sys
import yaml
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architectures.severity_classifier import SeverityClassifier
from config.constants import CLASS_NAMES


def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ColorJitter(brightness=0.1, contrast=0.1),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    val_tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    train_dir = os.path.join(cfg["paths"]["processed_dir"], "severity", "train")
    val_dir = os.path.join(cfg["paths"]["processed_dir"], "severity", "val")

    train_ds = datasets.ImageFolder(train_dir, transform=train_tf)
    val_ds = datasets.ImageFolder(val_dir, transform=val_tf)

    train_loader = DataLoader(train_ds, batch_size=16, shuffle=True, num_workers=2)
    val_loader = DataLoader(val_ds, batch_size=16, shuffle=False, num_workers=2)

    # Inverse-frequency class weights - safety net against whatever residual
    # class imbalance survives the offline augmentation step (dataset sizes
    # differ class to class since raw photo counts do), so a minority class
    # isn't cheaply ignored by the loss just because it has fewer images.
    class_counts = torch.bincount(torch.tensor(train_ds.targets), minlength=len(CLASS_NAMES)).float()
    class_weights = (class_counts.sum() / (len(CLASS_NAMES) * class_counts)).to(device)
    print(f"Train class counts: {class_counts.tolist()}  ->  loss weights: {class_weights.tolist()}")

    model = SeverityClassifier(num_classes=len(CLASS_NAMES)).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    best_acc = 0.0
    os.makedirs(cfg["paths"]["checkpoints_dir"], exist_ok=True)

    for epoch in range(30):
        model.train()
        for images, labels in tqdm(train_loader, desc=f"Epoch {epoch+1} [train]"):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, labels)
            loss.backward()
            optimizer.step()

        model.eval()
        correct, total = 0, 0
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                preds = outputs.argmax(dim=1)
                correct += (preds == labels).sum().item()
                total += labels.size(0)

        val_acc = correct / total
        print(f"Epoch {epoch+1}: val_accuracy={val_acc:.4f}")

        if val_acc > best_acc:
            best_acc = val_acc
            ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "severity_classifier_best.pth")
            torch.save(model.state_dict(), ckpt_path)
            print(f"  -> saved new best checkpoint (acc={best_acc:.4f})")


if __name__ == "__main__":
    main()
