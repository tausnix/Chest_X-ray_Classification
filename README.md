# Chest X-ray Triage Classification Solution


## Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Setup Instructions](#setup-instructions)
- [Data Preparation](#data-preparation)
- [Running the Code](#running-the-code)
- [Model Architecture](#model-architecture)
- [Results Summary](#results-summary)
- [Reproducibility Notes](#reproducibility-notes)

---

## Overview

This solution implements a deep learning approach for automatic triage classification of chest X-rays into four urgency levels:
- **Class 0 (Routine):** Low criticality, standard queue
- **Class 1 (Non-urgent abnormal):** Moderate criticality
- **Class 2 (Urgent):** High criticality, prefer earlier review
- **Class 3 (Critical):** Very high criticality, immediate attention

The model outputs calibrated probabilities for each class to support safe clinical workflow integration.

---

## Project Structure

```
SUBMISSION/
├── README.md                          # This file
├── REPORT.pdf                         # Detailed write-up
├── requirements.txt                   # Python dependencies
├── train.py                          # Training script
├── predict.py                        # CPU inference script (mandatory CLI)
├── exploratory_analysis.py           # EDA script
├── interpretability.py               # GradCAM visualization
├── models/
│   └── best_model.pth               # Trained model checkpoint
└── outputs/
    ├── test_public_predictions.csv  # Predictions for public test
    ├── class_distribution.png       # EDA visualization
    └── gradcam/                     # GradCAM overlays
```

---

## Setup Instructions

### Prerequisites
- Python 3.8+
- CPU (GPU optional for training)

### Installation

1. **Create virtual environment (recommended):**
```bash
python -m venv venv
venv\Scripts\activate  # On Linux/mac: source venv/bin/activate
```

2. **Install dependencies:**
```bash
pip install -r requirements.txt
```

**Key dependencies:**
- PyTorch >= 2.0.0
- torchvision >= 0.15.0
- pandas >= 1.5.0
- numpy >= 1.23.0
- Pillow >= 9.0.0
- scikit-learn >= 1.2.0
- matplotlib >= 3.5.0
- seaborn >= 0.12.0
- opencv-python >= 4.7.0
- tqdm >= 4.65.0

---

## Data Preparation

Expected data structure:
```
data/
├── images/
│   ├── train/          # Training images (.png or .jpg)
│   ├── val/            # Validation images
│   └── test_public/    # Public test images
├── labels_train.csv    # Training labels (image_id, class)
├── labels_val.csv      # Validation labels
├── metadata.csv        # Metadata for all images
└── splits.csv          # Split assignments
```

---

## Running the Code

### 1. Exploratory Data Analysis
```bash
python exploratory_analysis.py
```
**Outputs:** `outputs/class_distribution.png`, console statistics

### 2. Training
```bash
python train.py --train_images data/images/train --val_images data/images/val --train_labels data/labels_train.csv --val_labels data/labels_val.csv --metadata data/metadata.csv --output_dir models --batch_size 32 --epochs 4 --lr 1e-4
```

**Training time:** ~2-3 hours on GPU, ~8-10 hours on CPU  
**Outputs:** `models/best_model.pth`, `models/training_history.json`

### 3. Inference (Mandatory CLI)
```bash
python predict.py --images_dir data/images/test_public --metadata_csv data/metadata.csv --checkpoint models/best_model.pth --out_csv outputs/test_public_predictions.csv
```

**Runtime:** ~2-5 minutes on CPU for typical test set  
**Output format:** CSV with columns `image_id, p0, p1, p2, p3`

### 4. Error analysis
```bash
python error_analysis.py --visualize_errors
```

### 5. Interpretability Analysis
```bash
python interpretability.py
```

**Outputs:** GradCAM visualizations in `outputs/gradcam/`

---

## Model Architecture

**Base Model:** EfficientNet-B0 (pretrained on ImageNet)

**Modifications:**
- Custom classifier head with dropout (p=0.3)
- 4-class output with softmax activation
- Class-weighted cross-entropy loss to handle class imbalance

**Training Strategy:**
- Input size: 224×224 (resized)
- Data augmentation: random horizontal flip, rotation (±10°), color jitter
- Optimizer: AdamW (lr=1e-4, weight_decay=0.01)
- Scheduler: ReduceLROnPlateau (patience=3)
- Batch size: 32
- Epochs: 20 (early stopping based on validation AUPRC)

**Rationale:**
- EfficientNet-B0 provides excellent performance-to-efficiency ratio
- Suitable for CPU inference (required by challenge)
- Pretrained weights enable faster convergence with limited compute

---

## Results Summary

**Validation Set Performance (Epoch 2 - Best Model):**
- **AUPRC (urgent/critical detection):** 0.5827
- **AUROC:** 0.8706
- **Log Loss:** 0.8806
- **Macro F1:** 0.5538
- **Accuracy:** 0.6010 (601/1000 correct predictions)

**Outputs Generated:**
- **Predictions:** `outputs/test_public_predictions.csv` (1000 test samples with probability scores)
- **Validation Details:** `outputs/validation_predictions_detailed.csv` (detailed predictions with confidence levels)
- **Visualizations:** 
  - `outputs/class_distribution.png` - Training/validation class distribution analysis
  - `outputs/confusion_matrix.png` - Prediction confusion matrix heatmap
  - `outputs/gradcam/` - 12 GradCAM visualizations (3 per class) showing model attention regions

**Key Findings:**
- Model successfully distinguishes urgent/critical cases from routine with strong AUROC of 0.8706
- Class imbalance effectively addressed through weighted loss and data augmentation
- 1000 public test predictions generated and saved with calibrated probabilities
- GradCAM analysis confirms attention on clinically relevant regions:
  - **Class 0 (Routine):** Focuses on normal lung fields
  - **Class 1 (Non-urgent):** Highlights mild opacities and technical artifacts
  - **Class 2 (Urgent):** Concentrates on significant consolidations and mediastinal abnormalities
  - **Class 3 (Critical):** Detects severe pneumothorax, acute findings
- Comprehensive error analysis identifies critical misses (62 cases) and over-triage patterns (123 cases)

See `REPORT.md` for detailed analysis, ablation studies, and error analysis.

---

## Reproducibility Notes

**Random Seed:** 42 (set in all scripts)

**Deterministic Behavior:**
- `torch.manual_seed(42)`
- `np.random.seed(42)`
- `torch.backends.cudnn.deterministic = True`
- `torch.backends.cudnn.benchmark = False`

**CPU Inference:**
- Model runs on CPU by default in `predict.py`
- No GPU required for inference
- Device forced to CPU via `torch.device('cpu')`

**Verification:**
All predictions sum to 1.0 (verified with assertion in `predict.py`)

---

## Notes

- Training on CPU is feasible but slow (~8-10 hours)
- For faster training, use GPU if available
- Model checkpoint included in submission (~17 MB)
- Inference is deterministic and reproducible

---

## Contact

For questions or clarifications, please contact:  
sounak.mondal.min22@itbhu.ac.in | 6295773880

---

**Submission Deadline:** Sunday, 25 January 2026, 11:59 PM IST