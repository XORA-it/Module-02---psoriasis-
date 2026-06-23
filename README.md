# Module 2 — Attention-Enhanced Segmentation for Psoriasis Detection

Part of the **XORA** FYP (Faculty of Information Technology, University of
Moratuwa), supervised by Dr. S.C. Premaratne.

Skin-tone adaptive psoriasis detection using an **Attention U-Net** for
texture-aware lesion segmentation, plus a 3-class severity classifier
(Normal / Early Psoriasis / Psoriasis) with confidence percentages.

## Research novelty

Existing systems detect psoriasis mainly via **color/redness**, which fails
on darker skin tones and early-stage cases. This module instead detects
psoriasis via **silvery-white scaling texture**, using attention gates that
focus on scale patterns rather than just erythema — making detection more
consistent across the Fitzpatrick skin-tone spectrum.

## Status

| Component | Status |
|---|---|
| Dataset collection & CVAT masks | done |
| Skin-tone classifier (MobileNetV2) | done |
| Adaptive CLAHE preprocessing | done |
| Augmentation (LAB skin-tone simulation) | done |
| Attention U-Net training | in progress |
| Severity classifier training | pending |
| Evaluation (IoU / Dice / fairness) | pending |
| Flask API | pending |
| XORA web-app integration | pending |

## Setup

```bash
git clone https://github.com/Ora/module2-psoriasis-detection.git
cd module2-psoriasis-detection
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Then paste your already-completed implementations into these two files
(they currently raise `NotImplementedError` as placeholders):
- `services/skin_tone_classifier.py`
- `services/preprocessing_service.py`

## Training

**Local (VS Code)** — quick sanity check with a small subset of data:
```bash
python training/train_attention_unet.py
```

**Colab** — full training run on a free GPU:
open `notebooks/train_attention_unet_colab.ipynb`, mount Drive, run all cells.
Checkpoints save directly to Drive so progress survives disconnects.

After segmentation training:
```bash
python training/train_severity_classifier.py
```

## Evaluation

```bash
python evaluation/evaluate_segmentation.py   # overall IoU / Dice
python evaluation/fairness_metrics.py        # per-skin-tone breakdown
```

## Running the API

```bash
python api/app.py
```
Runs on `http://localhost:5002`. Test with:
```bash
curl -X POST -F "image=@sample.jpg" http://localhost:5002/predict
```

## Project structure

```
module2-psoriasis-detection/
├── config/              # paths, hyperparameters, class names
├── dataset/             # raw, processed, masks, augmented, splits (gitignored data)
├── models/
│   ├── architectures/   # attention_unet.py, severity_classifier.py
│   ├── losses.py
│   └── checkpoints/     # trained .pth weights (gitignored)
├── services/            # one file per pipeline stage + orchestrator
├── training/            # train_attention_unet.py, train_severity_classifier.py
├── evaluation/          # IoU/Dice + per-skin-tone fairness metrics
├── api/                 # Flask app, routes, response schema
├── notebooks/           # Colab training notebook
├── reports/             # interim/final report, slides
├── logs/                # tensorboard + training logs
└── tests/               # smoke tests
```
