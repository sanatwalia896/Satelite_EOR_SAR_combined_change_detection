# src/utils.py

"""
Utility functions for EO-SAR Change Detection
"""

import os
import json
import torch
import numpy as np
import matplotlib.pyplot as plt


# =============================================================================
# METRICS
# =============================================================================

class MetricsCalculator:

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.reset()

    def reset(self):
        self.tp = 0
        self.fp = 0
        self.fn = 0
        self.tn = 0

    @torch.no_grad()
    def update(self, logits: torch.Tensor, target: torch.Tensor):

        probs = torch.sigmoid(logits)

        pred = (probs > self.threshold).float()

        target = target.float()

        self.tp += ((pred == 1) & (target == 1)).sum().item()
        self.fp += ((pred == 1) & (target == 0)).sum().item()
        self.fn += ((pred == 0) & (target == 1)).sum().item()
        self.tn += ((pred == 0) & (target == 0)).sum().item()

    def compute(self):

        eps = 1e-8

        iou = self.tp / (self.tp + self.fp + self.fn + eps)

        precision = self.tp / (self.tp + self.fp + eps)

        recall = self.tp / (self.tp + self.fn + eps)

        f1 = 2 * precision * recall / (precision + recall + eps)

        return {
            'IoU': iou,
            'F1': f1,
            'Precision': precision,
            'Recall': recall
        }

    def confusion_matrix(self):

        return {
            'TP': self.tp,
            'FP': self.fp,
            'FN': self.fn,
            'TN': self.tn
        }


# =============================================================================
# CHECKPOINTING
# =============================================================================

def save_checkpoint(state: dict, path: str):

    torch.save(state, path)

    print(f'💾 Checkpoint saved → {path}')


def load_checkpoint(path: str, model, optimizer=None, scheduler=None):

    ckpt = torch.load(path, map_location='cpu')

    model.load_state_dict(ckpt['model_state'])

    print('✅ Model weights loaded')

    if optimizer is not None and 'optimizer_state' in ckpt:
        try:
            optimizer.load_state_dict(ckpt['optimizer_state'])
            print('✅ Optimizer state restored')
        except Exception as e:
            print(f'⚠️ Optimizer state skipped: {e}')

    if scheduler is not None and 'scheduler_state' in ckpt:
        try:
            scheduler.load_state_dict(ckpt['scheduler_state'])
            print('✅ Scheduler state restored')
        except Exception as e:
            print(f'⚠️ Scheduler state skipped: {e}')

    print(f'✅ Checkpoint loaded from {path}')

    return (
        ckpt.get('epoch', 0),
        ckpt.get('best_iou', 0),
        ckpt.get('best_f1', 0)
    )


# =============================================================================
# TRAINING CURVES
# =============================================================================

def plot_training_curves(history: dict, save_dir: str):

    os.makedirs(save_dir, exist_ok=True)

    epochs = range(1, len(history['train_loss']) + 1)

    plt.figure(figsize=(10, 5))

    plt.plot(epochs, history['train_loss'], label='Train Loss')
    plt.plot(epochs, history['val_loss'], label='Val Loss')

    plt.xlabel('Epoch')
    plt.ylabel('Loss')

    plt.title('Training Curves')

    plt.legend()

    save_path = os.path.join(save_dir, 'training_curves.png')

    plt.savefig(save_path, bbox_inches='tight')

    plt.close()

    print(f'✅ Training curves saved → {save_path}')