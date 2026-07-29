"""
Evaluate the trained severity classifier checkpoint on the
train/val/test splits under dataset/processed/severity/.
Reports overall accuracy, per-class accuracy, and a confusion matrix.
"""

import os
import sys
import yaml
import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architectures.severity_classifier import SeverityClassifier
from config.constants import CLASS_NAMES

# dataset/processed/severity/<split>/<folder> is prefixed 0_/1_/2_ so
# ImageFolder's alphabetical class order lines up with CLASS_NAMES.
EXPECTED_FOLDERS = ["0_Normal", "1_Early_Psoriasis", "2_Psoriasis"]

_tf = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def evaluate_split(model, device, processed_dir, split_name):
    split_dir = os.path.join(processed_dir, "severity", split_name)
    if not os.path.isdir(split_dir):
        print(f"skip {split_name}: {split_dir} not found")
        return

    ds = datasets.ImageFolder(split_dir, transform=_tf)
    if ds.classes != EXPECTED_FOLDERS:
        print(f"WARNING: {split_name} class folders {ds.classes} != {EXPECTED_FOLDERS} "
              f"- CLASS_NAMES mapping may be wrong for this split")

    loader = DataLoader(ds, batch_size=16, shuffle=False)

    confusion = [[0] * len(CLASS_NAMES) for _ in range(len(CLASS_NAMES))]
    correct, total = 0, 0
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            for t, p in zip(labels.tolist(), preds.tolist()):
                confusion[t][p] += 1
            correct += (preds == labels).sum().item()
            total += labels.size(0)

    print(f"\n{split_name} (n={total})")
    print(f"  Accuracy: {correct / total:.4f} ({correct}/{total})")

    print(f"  {'':<16}" + "".join(f"pred_{n[:6]:<10}" for n in CLASS_NAMES))
    for i, row in enumerate(confusion):
        row_total = sum(row)
        acc_str = f"{row[i] / row_total:.2f}" if row_total else "n/a"
        print(f"  true_{CLASS_NAMES[i][:11]:<11}" + "".join(f"{v:<15}" for v in row)
              + f" acc={acc_str}")


def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = SeverityClassifier(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "severity_classifier_best.pth")
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    for split_name in ("train", "val", "test"):
        evaluate_split(model, device, cfg["paths"]["processed_dir"], split_name)


if __name__ == "__main__":
    main()
