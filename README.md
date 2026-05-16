# Hybrid Pseudo-Siamese EO–SAR Change Detection Network

A deep learning framework for heterogeneous multimodal change detection between Electro-Optical (EO) and Synthetic Aperture Radar (SAR) imagery, developed as part of the AI Research Intern technical assessment for GalaxEye Space.

The project focuses on post-disaster building damage detection using paired EO and SAR imagery. Unlike homogeneous optical-optical change detection, EO–SAR multimodal change detection is significantly more challenging due to the large modality gap between visual semantic information and radar scattering characteristics.

The proposed system combines modality-aware dual encoders, attention-guided discrepancy refinement, and transformer-style cross-modal fusion to perform binary semantic segmentation of damaged regions.

---

# Problem Statement

Given:

* a pre-event EO RGB image,
* a post-event SAR image,
* and a binary change mask,

the objective is to predict structurally changed or damaged regions at the pixel level.

The task is formulated as a binary semantic segmentation problem:

* `0` → unchanged region
* `1` → changed/damaged region

---

# Proposed Architecture

The final architecture is a hybrid pseudo-Siamese multimodal segmentation framework consisting of:

* ImageNet-pretrained ResNet50 EO encoder
* Sentinel-1 self-supervised pretrained ResNet50 SAR encoder
* SAR-specific preprocessing and speckle reduction
* Multiscale absolute feature differencing
* CBAM-based attention refinement
* Transformer-style cross-attention bottleneck fusion
* Attention U-Net decoder
* Hybrid BCE + Dice + Focal loss optimization

---

# Key Architectural Decisions

## Why Pseudo-Siamese Instead of Siamese?

EO and SAR imagery contain fundamentally different feature distributions:

* EO captures semantic appearance and texture
* SAR captures radar scattering and structural responses

Using separate encoder weights allows each modality to learn specialized representations while preserving structural compatibility for fusion.

---

## Why CNN Encoders Instead of Pure ViTs?

CNN-based ResNet feature pyramids integrate naturally with U-Net style decoders and provide strong multiscale spatial localization for dense segmentation tasks.

Transformer-style fusion was introduced only at the bottleneck stage to improve semantic alignment while maintaining computational efficiency.

---

## Why CBAM?

EO–SAR feature differences contain significant noise caused by SAR speckle and scattering inconsistencies.

CBAM refinement blocks were introduced to:

* suppress noisy activations,
* improve spatial localization,
* and emphasize structurally meaningful change regions.

---

# Training Strategy

The model was trained using several engineering optimizations to improve convergence under limited-resource environments.

## Implemented Techniques

* Mixed Precision Training (AMP)
* Patch-based training
* Positive patch sampling
* Gradient clipping
* Two-stage fine-tuning
* Automatic checkpoint recovery
* Subset-based continuation training

---

# Hybrid Loss Function

The final loss function combines:

* Binary Cross Entropy
* Dice Loss
* Focal Loss

$$
\mathcal{L}_{total}
===================

0.4\mathcal{L}*{BCE}
+
0.4\mathcal{L}*{Dice}
+
0.2\mathcal{L}_{Focal}
$$

This combination improves:

* segmentation overlap quality,
* minority-class learning,
* and training stability.

---

# Validation Results

| Metric    | Best Validation Score |
| --------- | --------------------- |
| IoU       | 0.4371                |
| F1 Score  | 0.6083                |
| Precision | 0.5690                |
| Recall    | 0.6534                |

---

# Test Results

| Metric    | Test Score |
| --------- | ---------- |
| IoU       | 0.1207     |
| F1 Score  | 0.2154     |
| Precision | 0.1321     |
| Recall    | 0.5827     |

The reduced test performance highlights the difficulty of generalizing across heterogeneous EO–SAR disaster scenarios and domain shifts.

---

# Qualitative Results

## Training Curves

(Add `training_curves.png` here)

---

## Prediction Visualizations

(Add `predictions.png` here)

---

## Error Analysis

(Add `error_analysis.png` here)

---

# Repository Structure

```text
.
├── src/
│   ├── models.py         # Hybrid Pseudo-Siamese network architecture
│   ├── dataset.py        # GeoTIFF dataset & DataLoader utilities
│   ├── losses.py         # Hybrid BCE + Dice + Focal loss
│   ├── train.py          # Training script
│   ├── evaluate.py       # Evaluation script
│   ├── inference.py      # Single-image inference with sliding window
│   └── utils.py          # Metrics, checkpointing, plotting
├── Training/
├── Reports/
├── visualizations/
├── requirements.txt
├── timelog.txt
└── README.md
```

---

# Installation

```bash
pip install -r requirements.txt
```

---

# Training

```bash
python train.py
```

---

# Evaluation

```bash
python evaluate.py
```

---

# Model Weights

Download pretrained model weights here:

[Download Model Weights (Google Drive)](https://drive.google.com/drive/folders/1qkwk2RXLAazvtz95b1gwWCwVE1y0LRgM?usp=sharing)

---

# Engineering Constraints

The project was developed primarily using Google Colab free-tier GPUs under strict runtime and memory limitations.

Several practical engineering strategies were introduced to maintain stable training under constrained compute environments, including:

* staged encoder freezing,
* mixed precision optimization,
* checkpoint recovery,
* and subset-based continuation training.

---

# Future Improvements

Potential future directions include:

* stronger SAR-specific augmentation,
* multimodal self-supervised pretraining,
* transformer-based global fusion,
* and domain adaptation for EO–SAR generalization.

---

# Author

Sanat Walia

AI Research Intern Technical Assessment Submission for GalaxEye Space
