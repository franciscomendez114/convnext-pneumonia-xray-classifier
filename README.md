# Pneumonia Classification from Chest X-Rays

Binary chest X-ray classification using ImageNet-pretrained ConvNeXt-Small,
class-weighted loss, mixed precision, and two-stage transfer learning.

## Historical experimental result

| Validation metric | Retained value |
| --- | ---: |
| Accuracy | **0.9802** |
| Pneumonia F1 | **0.9864** |
| ROC AUC near selected checkpoint | **0.9942** |

These values came from the original notebook's random 75/25 split after
combining all dataset folders. The portfolio notebook corrects that evaluation
design by preserving the official test set, so the values above are explicitly
presented as historical—not as untouched test-set performance.

![Historical validation confusion matrix](assets/historical-confusion-matrix.png)

## Model and training

- ImageNet-pretrained **ConvNeXt-Small**
- Binary classifier head
- 224×224 input resolution
- Weighted binary cross-entropy
- Mixed-precision training
- Gradient clipping
- Cosine learning-rate schedules
- Stage 1: frozen feature extractor
- Stage 2: full fine-tuning with discriminative learning rates

```mermaid
flowchart TD
    A["Chest X-ray"] --> B["Resize and augment"]
    B --> C["ConvNeXt-Small features"]
    C --> D["Binary classifier"]
    D --> E["Normal or pneumonia"]
```

## Dataset

This project uses Kaggle's
[Chest X-Ray Images (Pneumonia)](https://www.kaggle.com/datasets/paultimothymooney/chest-xray-pneumonia)
dataset. It is organized into train, validation, and test folders with normal
and pneumonia subdirectories. Dataset files are downloaded at runtime and are
not included in this repository.

![Example chest X-ray](assets/sample-xray.png)

## Corrected evaluation design

The cleaned notebook:

1. Uses only the official training folder for model development.
2. Creates a reproducible, stratified validation split from that folder.
3. Keeps the official test folder untouched until final evaluation.
4. Computes class weighting from the actual training partition.
5. Selects checkpoints using validation ROC AUC.

The corrected pipeline has not been retrained in this repository package, so it
does not invent a new official test score.

## Repository structure

```text
.
├── assets/
│   ├── historical-confusion-matrix.png
│   └── sample-xray.png
├── notebooks/
│   └── convnext_pneumonia_xray.ipynb
├── .gitignore
├── LICENSE
├── README.md
└── requirements.txt
```

## Running the notebook

1. Open the notebook in Google Colab, Kaggle, or another GPU environment.
2. Run the dependency cell.
3. Authenticate with Kaggle if prompted.
4. Run the cells sequentially.
5. Report final metrics only from the official test-set section.

## Medical disclaimer

This repository is an educational machine-learning project. It is **not a
medical device**, has not undergone clinical validation, and must not be used
for diagnosis or treatment decisions.

Performance may change across hospitals, devices, patient groups, and imaging
protocols. A clinically meaningful study would require external validation,
calibration analysis, uncertainty estimation, careful bias assessment, and
comparison with qualified clinicians.
