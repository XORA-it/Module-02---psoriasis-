"""
Single entry point that regenerates every metric and diagram used in the
FYP report: segmentation metrics (Part 1), severity-classifier metrics
(Part 2), per-skin-tone fairness (Part 3), training curves (Part 4),
qualitative predictions (Part 5), and a text summary (Part 6).

Run: python evaluation/evaluate_all.py
Outputs land in evaluation/reports/.
"""

import os
import sys
from datetime import date

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
import matplotlib.pyplot as plt
import seaborn as sns
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from models.architectures.attention_unet import AttentionUNet
from models.architectures.severity_classifier import SeverityClassifier
from training.dataloaders import PsoriasisSegmentationDataset
from services.skin_tone_classifier import classify_skin_tone
from services.preprocessing_service import preprocess_image
from services.postprocessing_service import clean_mask
from config.constants import CLASS_NAMES

REPORTS_DIR = "evaluation/reports"

# ---- dark-navy / teal report theme, shared by every figure ----
NAVY = "#0A1628"
PANEL = "#122036"
TEAL = "#00B4D8"
PURPLE = "#9D4EDD"
RED = "#EF476F"
TEXT = "#E7EDF5"
GRID = "#1E3350"


def _style_fig_bg(fig):
    fig.patch.set_facecolor(NAVY)


def _style_axes(fig, axes):
    _style_fig_bg(fig)
    for ax in np.atleast_1d(axes).flatten():
        ax.set_facecolor(PANEL)
        ax.tick_params(colors=TEXT, labelsize=9)
        ax.xaxis.label.set_color(TEXT)
        ax.yaxis.label.set_color(TEXT)
        ax.title.set_color(TEXT)
        for spine in ax.spines.values():
            spine.set_color(GRID)
        ax.grid(color=GRID, alpha=0.5, linewidth=0.6)


def _save(fig, name):
    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, name)
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved: {path}")


# ============================================================
# PART 1: Segmentation metrics
# ============================================================

def compute_seg_metrics(logits, targets, threshold=0.5, smooth=1e-6):
    probs = torch.sigmoid(logits)
    preds = (probs > threshold).float()
    tp = (preds * targets).sum()
    fp = (preds * (1 - targets)).sum()
    fn = ((1 - preds) * targets).sum()
    dice = (2 * tp + smooth) / (preds.sum() + targets.sum() + smooth)
    iou = (tp + smooth) / (tp + fp + fn + smooth)
    precision = (tp + smooth) / (tp + fp + smooth)
    recall = (tp + smooth) / (tp + fn + smooth)
    return iou.item(), dice.item(), precision.item(), recall.item()


def run_segmentation_eval(cfg, device):
    ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "attention_unet_best.pth")
    test_csv = os.path.join(cfg["paths"]["splits_dir"], "test.csv")

    if not os.path.exists(ckpt_path):
        print(f"WARNING: {ckpt_path} not found - skipping segmentation evaluation")
        return None
    if not os.path.exists(test_csv):
        print(f"WARNING: {test_csv} not found - skipping segmentation evaluation")
        return None

    model = AttentionUNet().to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    test_df = pd.read_csv(test_csv)
    test_ds = PsoriasisSegmentationDataset(test_csv, image_size=cfg["image"]["input_size"])
    loader = DataLoader(test_ds, batch_size=1, shuffle=False)

    per_image = []
    with torch.no_grad():
        for idx, (images, masks) in enumerate(loader):
            images, masks = images.to(device), masks.to(device)
            logits = model(images)
            iou, dice, precision, recall = compute_seg_metrics(logits, masks)
            row = test_df.iloc[idx]
            per_image.append({
                "filename": os.path.basename(row["image_path"]),
                "skin_tone_group": row["skin_tone_group"],
                "label": row["label"],
                "iou": iou, "dice": dice, "precision": precision, "recall": recall,
            })

    per_image_df = pd.DataFrame(per_image)
    means = per_image_df[["iou", "dice", "precision", "recall"]].mean().to_dict()

    print(f"{'Metric':<15}{'Value':<10}")
    for key, label in (("iou", "IoU"), ("dice", "Dice"), ("precision", "Precision"), ("recall", "Recall")):
        print(f"{label:<15}{means[key]:.4f}")

    fig, ax = plt.subplots(figsize=(7, 5))
    labels = ["IoU", "Dice", "Precision", "Recall"]
    values = [means["iou"], means["dice"], means["precision"], means["recall"]]
    ax.bar(labels, values, color=TEAL, edgecolor=TEXT, linewidth=0.8)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Attention U-Net Segmentation Performance")
    for i, v in enumerate(values):
        ax.text(i, v + 0.02, f"{v:.3f}", ha="center", color=TEXT, fontsize=9)
    _style_axes(fig, ax)
    _save(fig, "segmentation_metrics.png")

    return {"per_image_df": per_image_df, "means": means, "model": model}


# ============================================================
# PART 2: Severity classifier metrics
# ============================================================

def run_severity_eval(cfg, device):
    ckpt_path = os.path.join(cfg["paths"]["checkpoints_dir"], "severity_classifier_best.pth")
    test_dir = os.path.join(cfg["paths"]["processed_dir"], "severity", "test")

    if not os.path.exists(ckpt_path):
        print(f"WARNING: {ckpt_path} not found - skipping severity classifier evaluation")
        return None
    if not os.path.isdir(test_dir):
        print(f"WARNING: {test_dir} not found - skipping severity classifier evaluation")
        return None

    model = SeverityClassifier(num_classes=len(CLASS_NAMES), pretrained=False).to(device)
    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    model.eval()

    tf = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])
    ds = datasets.ImageFolder(test_dir, transform=tf)
    # dataset/processed/severity/*/ folders are prefixed 0_/1_/2_ so
    # ImageFolder's alphabetical class order lines up with CLASS_NAMES.
    expected_folders = ["0_Normal", "1_Early_Psoriasis", "2_Psoriasis"]
    if ds.classes != expected_folders:
        print(f"WARNING: class folders {ds.classes} != {expected_folders} - "
              f"CLASS_NAMES mapping may be wrong")
    loader = DataLoader(ds, batch_size=16, shuffle=False)

    n_classes = len(CLASS_NAMES)
    confusion = np.zeros((n_classes, n_classes), dtype=int)
    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            preds = model(images).argmax(dim=1)
            for t, p in zip(labels.tolist(), preds.tolist()):
                confusion[t][p] += 1

    total = int(confusion.sum())
    accuracy = confusion.trace() / total if total else 0.0

    per_class = {}
    for i, name in enumerate(CLASS_NAMES):
        tp = confusion[i, i]
        fp = confusion[:, i].sum() - tp
        fn = confusion[i, :].sum() - tp
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall = tp / (tp + fn) if (tp + fn) else 0.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        per_class[name] = {"precision": precision, "recall": recall, "f1": f1}

    print(f"\nOverall accuracy: {accuracy:.4f} ({int(confusion.trace())}/{total})")
    print(f"{'Class':<18}{'Precision':<12}{'Recall':<12}{'F1':<10}")
    for name in CLASS_NAMES:
        m = per_class[name]
        print(f"{name:<18}{m['precision']:<12.4f}{m['recall']:<12.4f}{m['f1']:<10.4f}")

    # confusion matrix heatmap - counts + row-normalized percentages per cell
    row_totals = confusion.sum(axis=1, keepdims=True)
    percentages = np.divide(
        confusion, row_totals, out=np.zeros_like(confusion, dtype=float), where=row_totals != 0
    ) * 100
    annot = np.empty_like(confusion, dtype=object)
    for i in range(n_classes):
        for j in range(n_classes):
            annot[i, j] = f"{confusion[i, j]}\n({percentages[i, j]:.1f}%)"

    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(
        confusion, annot=annot, fmt="", cmap=sns.dark_palette(TEAL, as_cmap=True),
        xticklabels=CLASS_NAMES, yticklabels=CLASS_NAMES, cbar=True, ax=ax,
        linewidths=0.5, linecolor=NAVY, annot_kws={"color": "white", "fontsize": 10},
    )
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title("Severity Classifier Confusion Matrix")
    _style_axes(fig, ax)
    ax.grid(False)  # heatmap already draws its own cell grid via linewidths
    _save(fig, "confusion_matrix.png")

    # per-class precision/recall/F1 grouped bar chart
    fig2, ax2 = plt.subplots(figsize=(8, 5))
    x = np.arange(n_classes)
    width = 0.25
    colors_map = {"precision": TEAL, "recall": PURPLE, "f1": RED}
    for i, m in enumerate(("precision", "recall", "f1")):
        vals = [per_class[name][m] for name in CLASS_NAMES]
        ax2.bar(x + (i - 1) * width, vals, width, label=m.capitalize(), color=colors_map[m])
    ax2.set_xticks(x)
    ax2.set_xticklabels(CLASS_NAMES)
    ax2.set_ylim(0, 1.1)
    ax2.set_ylabel("Score")
    ax2.set_title("Per-Class Classification Metrics")
    _style_axes(fig2, ax2)
    ax2.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    _save(fig2, "classification_report.png")

    return {"accuracy": accuracy, "confusion": confusion, "per_class": per_class}


# ============================================================
# PART 3: Fairness metrics (per skin tone)
# ============================================================

def run_fairness_eval(cfg, seg_results):
    if seg_results is None:
        print("WARNING: segmentation results unavailable - skipping fairness evaluation")
        return None

    per_image_df = seg_results["per_image_df"]
    groups = cfg["skin_tone"]["groups"]

    print(f"{'Skin Tone':<10}{'N':<6}{'Mean IoU':<12}{'Mean Dice':<12}")
    summary = {}
    for group in groups:
        sub = per_image_df[per_image_df["skin_tone_group"] == group]
        n = len(sub)
        if n == 0:
            print(f"{group:<10}{0:<6}{'N/A':<12}{'N/A':<12}")
            summary[group] = {"n": 0, "iou": None, "dice": None}
            continue
        mean_iou = sub["iou"].mean()
        mean_dice = sub["dice"].mean()
        print(f"{group:<10}{n:<6}{mean_iou:<12.4f}{mean_dice:<12.4f}")
        summary[group] = {"n": n, "iou": mean_iou, "dice": mean_dice}

    # Disease-only breakdown (excludes Normal images, whose all-black mask
    # makes a correct prediction trivially score IoU=1.0 and inflates the
    # overall average) - this is the harder, more honest number for lesion
    # segmentation quality, and the one that actually stresses the
    # skin-tone-adaptive preprocessing this project is built around.
    disease_df = per_image_df[per_image_df["label"] != "Normal"]
    print(f"\nDisease-only (Early Psoriasis + Psoriasis, N={len(disease_df)}):")
    print(f"  Mean IoU:  {disease_df['iou'].mean():.4f}")
    print(f"  Mean Dice: {disease_df['dice'].mean():.4f}")

    disease_summary = {}
    print(f"\n{'Skin Tone':<10}{'N':<6}{'Mean IoU':<12}{'Mean Dice':<12}  (disease-only)")
    for group in groups:
        sub = disease_df[disease_df["skin_tone_group"] == group]
        n = len(sub)
        if n == 0:
            print(f"{group:<10}{0:<6}{'N/A':<12}{'N/A':<12}")
            disease_summary[group] = {"n": 0, "iou": None, "dice": None}
            continue
        mean_iou = sub["iou"].mean()
        mean_dice = sub["dice"].mean()
        print(f"{group:<10}{n:<6}{mean_iou:<12.4f}{mean_dice:<12.4f}")
        disease_summary[group] = {"n": n, "iou": mean_iou, "dice": mean_dice}

    overall_iou = per_image_df["iou"].mean()

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(groups))
    width = 0.35
    iou_vals = [summary[g]["iou"] or 0 for g in groups]
    dice_vals = [summary[g]["dice"] or 0 for g in groups]
    ax.bar(x - width / 2, iou_vals, width, label="IoU", color=TEAL)
    ax.bar(x + width / 2, dice_vals, width, label="Dice", color=PURPLE)
    ax.axhline(overall_iou, color=RED, linestyle="--", linewidth=1.2,
               label=f"Overall mean IoU ({overall_iou:.3f})")
    ax.set_xticks(x)
    ax.set_xticklabels(groups)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score")
    ax.set_title("Fairness Evaluation Across Fitzpatrick Skin Tone Groups")
    _style_axes(fig, ax)
    ax.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    _save(fig, "fairness_metrics.png")

    # skin-tone distribution pie chart
    fig2, ax2 = plt.subplots(figsize=(6, 6))
    _style_fig_bg(fig2)
    palette = {groups[i]: c for i, c in enumerate([TEAL, PURPLE, RED][:len(groups)])}
    nonzero = [(g, summary[g]["n"]) for g in groups if summary[g]["n"] > 0]
    if nonzero:
        labels2 = [g for g, _ in nonzero]
        sizes = [c for _, c in nonzero]
        cols2 = [palette[g] for g, _ in nonzero]
        ax2.pie(
            sizes, labels=labels2, colors=cols2, autopct="%1.1f%%",
            textprops={"color": TEXT}, wedgeprops={"edgecolor": NAVY, "linewidth": 1.5},
        )
    else:
        ax2.text(0.5, 0.5, "No data", color=TEXT, ha="center", va="center")
    ax2.set_title("Test Set Skin Tone Distribution", color=TEXT)
    _save(fig2, "skin_tone_distribution.png")

    # all-images vs disease-only comparison, overall and per skin tone -
    # the gap here is exactly the "Normal images inflate IoU" effect
    fig3, ax3 = plt.subplots(figsize=(9, 5))
    cats = ["Overall"] + groups
    all_vals = [overall_iou] + [summary[g]["iou"] or 0 for g in groups]
    disease_vals = [disease_df["iou"].mean()] + [disease_summary[g]["iou"] or 0 for g in groups]
    x = np.arange(len(cats))
    width = 0.35
    ax3.bar(x - width / 2, all_vals, width, label="All images", color=TEAL)
    ax3.bar(x + width / 2, disease_vals, width, label="Disease-only", color=RED)
    ax3.set_xticks(x)
    ax3.set_xticklabels(cats)
    ax3.set_ylim(0, 1.1)
    ax3.set_ylabel("Mean IoU")
    ax3.set_title("Segmentation IoU: All Images vs Disease-Only")
    _style_axes(fig3, ax3)
    ax3.legend(facecolor=PANEL, edgecolor=GRID, labelcolor=TEXT)
    _save(fig3, "disease_only_iou.png")

    return {"all": summary, "disease_only": disease_summary,
            "disease_only_overall": {"n": len(disease_df), "iou": disease_df["iou"].mean(),
                                      "dice": disease_df["dice"].mean()}}


# ============================================================
# PART 4: Training history curves
# ============================================================

def load_training_history():
    """Prefer logs/training_logs/ (CSV/JSON), falling back to the
    tensorboard event files train_attention_unet.py actually writes -
    logs/training_logs/ only ever contains a placeholder .gitkeep, the
    real per-epoch Loss/train and Dice/val scalars live in
    logs/tensorboard/ instead."""
    logs_dir = "logs/training_logs"
    if os.path.isdir(logs_dir):
        candidates = sorted(f for f in os.listdir(logs_dir) if f.endswith((".csv", ".json")))
        if candidates:
            path = os.path.join(logs_dir, candidates[0])
            if path.endswith(".csv"):
                df = pd.read_csv(path)
                return df["train_loss"].tolist(), df["val_dice"].tolist()
            import json
            with open(path) as f:
                data = json.load(f)
            return data["train_loss"], data["val_dice"]

    tb_dir = "logs/tensorboard"
    if os.path.isdir(tb_dir):
        try:
            from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
            ea = EventAccumulator(tb_dir)
            ea.Reload()
            tags = ea.Tags().get("scalars", [])
            if "Loss/train" in tags and "Dice/val" in tags:
                loss = [e.value for e in ea.Scalars("Loss/train")]
                dice = [e.value for e in ea.Scalars("Dice/val")]
                return loss, dice
        except Exception as exc:
            print(f"WARNING: could not read tensorboard logs ({exc})")

    return None, None


def run_training_curves():
    train_loss, val_dice = load_training_history()
    if not train_loss:
        print("No training logs found")
        return

    epochs = list(range(1, len(train_loss) + 1))
    best_epoch = int(np.argmax(val_dice)) + 1
    best_dice = max(val_dice)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    axes[0].plot(epochs, train_loss, color=TEAL, linewidth=1.6)
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Training Loss")

    axes[1].plot(epochs, val_dice, color=PURPLE, linewidth=1.6)
    axes[1].scatter([best_epoch], [best_dice], color=RED, zorder=5, s=60)
    axes[1].annotate(
        f"best epoch {best_epoch}\ndice={best_dice:.3f}",
        xy=(best_epoch, best_dice), xytext=(10, -30), textcoords="offset points",
        color=TEXT, fontsize=9, arrowprops=dict(arrowstyle="->", color=RED),
    )
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Dice")
    axes[1].set_title("Validation Dice")

    fig.suptitle("Attention U-Net Training History", color=TEXT, fontsize=13)
    _style_axes(fig, axes)
    _save(fig, "training_curves.png")


# ============================================================
# PART 5: Visual predictions
# ============================================================

def binary_iou(pred, gt, smooth=1e-6):
    pred_b = pred > 127
    gt_b = gt > 127
    intersection = np.logical_and(pred_b, gt_b).sum()
    union = np.logical_or(pred_b, gt_b).sum()
    return (intersection + smooth) / (union + smooth)


def run_visual_predictions(cfg, model, device, n=6):
    test_csv = os.path.join(cfg["paths"]["splits_dir"], "test.csv")
    if model is None or not os.path.exists(test_csv):
        print("WARNING: segmentation model or test.csv unavailable - skipping visual predictions")
        return

    df = pd.read_csv(test_csv).head(n)
    rows = []
    for _, row in df.iterrows():
        image = cv2.imread(row["image_path"])
        if image is None:
            print(f"WARNING: could not read {row['image_path']}, skipping")
            continue

        gt_mask = cv2.imread(row["mask_path"], cv2.IMREAD_GRAYSCALE)
        gt_mask = cv2.resize(gt_mask, (256, 256))
        gt_binary = (gt_mask > 127).astype(np.uint8) * 255

        raw_rgb = cv2.cvtColor(cv2.resize(image, (256, 256)), cv2.COLOR_BGR2RGB)

        skin_tone = classify_skin_tone(image)
        preprocessed = preprocess_image(image, skin_tone)  # model input, not for display
        tensor = torch.from_numpy(preprocessed).permute(2, 0, 1).unsqueeze(0).float().to(device)
        with torch.no_grad():
            probs = torch.sigmoid(model(tensor))
        pred_mask = clean_mask(probs.squeeze().cpu().numpy())

        overlay = raw_rgb.copy()
        overlay[pred_mask > 127] = [255, 60, 60]
        blended = cv2.addWeighted(raw_rgb, 0.5, overlay, 0.5, 0)

        rows.append({
            "filename": os.path.basename(row["image_path"]),
            "original": raw_rgb,
            "gt_mask": gt_binary,
            "pred_overlay": blended,
            "iou": binary_iou(pred_mask, gt_binary),
        })

    if not rows:
        return

    n_rows = len(rows)
    fig, axes = plt.subplots(n_rows, 3, figsize=(9, 3 * n_rows))
    if n_rows == 1:
        axes = axes.reshape(1, 3)

    for i, r in enumerate(rows):
        axes[i, 0].imshow(r["original"])
        axes[i, 0].set_ylabel(f"{r['filename']}\nIoU={r['iou']:.3f}", color=TEXT, fontsize=8,
                               rotation=0, labelpad=55, va="center")
        axes[i, 1].imshow(r["gt_mask"], cmap="gray", vmin=0, vmax=255)
        axes[i, 2].imshow(r["pred_overlay"])

        for j in range(3):
            axes[i, j].set_xticks([])
            axes[i, j].set_yticks([])

        if i == 0:
            axes[i, 0].set_title("Original", color=TEXT, fontsize=10)
            axes[i, 1].set_title("Ground Truth", color=TEXT, fontsize=10)
            axes[i, 2].set_title("Prediction", color=TEXT, fontsize=10)

    fig.suptitle("Attention U-Net Segmentation Predictions", color=TEXT, fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _style_axes(fig, axes)
    _save(fig, "visual_predictions.png")


# ============================================================
# PART 6: Summary report
# ============================================================

def write_summary(seg_results, severity_results, fairness_summary):
    lines = []
    lines.append("XORA Module 2 - Evaluation Summary")
    lines.append("=" * 35)
    lines.append(f"Date: {date.today().isoformat()}")
    if seg_results is not None:
        lines.append(f"Dataset: test set ({len(seg_results['per_image_df'])} images)")
    lines.append("")

    lines.append("SEGMENTATION (Attention U-Net):")
    if seg_results is not None:
        m = seg_results["means"]
        lines.append(f"  Mean IoU:       {m['iou']:.4f}")
        lines.append(f"  Mean Dice:      {m['dice']:.4f}")
        lines.append(f"  Mean Precision: {m['precision']:.4f}")
        lines.append(f"  Mean Recall:    {m['recall']:.4f}")
    else:
        lines.append("  N/A (checkpoint or test data not found)")
    lines.append("")

    lines.append("SEVERITY CLASSIFICATION (MobileNetV2):")
    if severity_results is not None:
        lines.append(f"  Overall Accuracy: {severity_results['accuracy'] * 100:.1f}%")
        for name in CLASS_NAMES:
            f1 = severity_results["per_class"][name]["f1"]
            lines.append(f"  {name} F1: {f1:.2f}")
    else:
        lines.append("  N/A (checkpoint or test data not found)")
    lines.append("")

    lines.append("FAIRNESS (Per Skin Tone, all images):")
    if fairness_summary is not None:
        for group, s in fairness_summary["all"].items():
            if s["n"] == 0:
                lines.append(f"  {group:<6} N=0 (no test samples)")
            else:
                lines.append(f"  {group:<6} IoU: {s['iou']:.4f}  Dice: {s['dice']:.4f}  (N={s['n']})")
        lines.append("")
        d = fairness_summary["disease_only_overall"]
        lines.append(f"FAIRNESS (Per Skin Tone, disease-only, N={d['n']}):")
        lines.append(f"  Overall disease-only IoU: {d['iou']:.4f}  Dice: {d['dice']:.4f}")
        for group, s in fairness_summary["disease_only"].items():
            if s["n"] == 0:
                lines.append(f"  {group:<6} N=0 (no disease samples)")
            else:
                lines.append(f"  {group:<6} IoU: {s['iou']:.4f}  Dice: {s['dice']:.4f}  (N={s['n']})")
    else:
        lines.append("  N/A")

    os.makedirs(REPORTS_DIR, exist_ok=True)
    path = os.path.join(REPORTS_DIR, "summary.txt")
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")
    print(f"Saved: {path}")


# ============================================================

def main():
    with open("config/config.yaml") as f:
        cfg = yaml.safe_load(f)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    os.makedirs(REPORTS_DIR, exist_ok=True)

    print("=" * 60)
    print("PART 1: Segmentation metrics")
    print("=" * 60)
    seg_results = run_segmentation_eval(cfg, device)

    print("\n" + "=" * 60)
    print("PART 2: Severity classifier metrics")
    print("=" * 60)
    severity_results = run_severity_eval(cfg, device)

    print("\n" + "=" * 60)
    print("PART 3: Fairness metrics")
    print("=" * 60)
    fairness_summary = run_fairness_eval(cfg, seg_results)

    print("\n" + "=" * 60)
    print("PART 4: Training history curves")
    print("=" * 60)
    run_training_curves()

    print("\n" + "=" * 60)
    print("PART 5: Visual predictions")
    print("=" * 60)
    model = seg_results["model"] if seg_results else None
    run_visual_predictions(cfg, model, device)

    print("\n" + "=" * 60)
    print("PART 6: Summary report")
    print("=" * 60)
    write_summary(seg_results, severity_results, fairness_summary)

    print("\nEvaluation complete. Reports saved to evaluation/reports/")


if __name__ == "__main__":
    main()
