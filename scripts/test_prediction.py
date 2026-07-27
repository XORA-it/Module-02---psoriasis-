import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import cv2
import torch
import numpy as np
import matplotlib.pyplot as plt

from services.skin_tone_classifier import classify_skin_tone
from services.preprocessing_service import preprocess_image
from services.postprocessing_service import clean_mask
from services.severity_classifier_service import classify_severity
from models.architectures.attention_unet import AttentionUNet

# ============================
# CONFIG — image path දෙන්න
# ============================
IMAGE_PATH = r"C:\Users\LOQ\OneDrive\Desktop\dataset\1_Early_Psoriasis\early_002.jpeg"  # ← ඔයාගේ image path
CHECKPOINT = r"models\checkpoints\attention_unet_best.pth"
# ============================

def predict(image_path):
    # Load model
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    model = AttentionUNet().to(device)
    model.load_state_dict(torch.load(CHECKPOINT, map_location=device))
    model.eval()
    print("Model loaded ✅")

    # Load image
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Image not found: {image_path}")
        return

    # Pipeline
    skin_tone = classify_skin_tone(image)
    preprocessed = preprocess_image(image, skin_tone)

    tensor = torch.from_numpy(preprocessed).permute(2,0,1).unsqueeze(0).float().to(device)
    with torch.no_grad():
        logits = model(tensor)
        probs = torch.sigmoid(logits)

    raw_mask = probs.squeeze().cpu().numpy()
    clean = clean_mask(raw_mask)

    label, confidence = classify_severity(preprocessed, clean)

    # Lesion coverage - informational only, not used for classification
    lesion_pixels = int((clean > 127).sum())
    total_pixels = 256 * 256
    coverage = lesion_pixels / total_pixels * 100

    # Results
    print(f"\n{'='*40}")
    print(f"Skin Tone:    {skin_tone}")
    print(f"Coverage:     {coverage:.1f}%")
    print(f"Prediction:   {label} ({confidence:.1f}% confidence)")
    print(f"{'='*40}")

    # Show images
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    axes[0].set_title('Original Image')
    axes[0].axis('off')

    axes[1].imshow(preprocessed)
    axes[1].set_title(f'Preprocessed\nSkin tone: {skin_tone}')
    axes[1].axis('off')

    axes[2].imshow(clean, cmap='gray')
    axes[2].set_title(f'Lesion Mask\nPrediction: {label} ({confidence:.1f}%)\nCoverage: {coverage:.1f}%')
    axes[2].axis('off')

    plt.suptitle(f'XORA Module 2 — Psoriasis Detection', fontsize=14)
    plt.tight_layout()

    # Save result
    result_path = 'result.png'
    plt.savefig(result_path, dpi=150, bbox_inches='tight')
    plt.show()
    print(f"\nResult saved: {result_path} ✅")


if __name__ == "__main__":
    predict(IMAGE_PATH)