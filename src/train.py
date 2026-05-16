# src/train.py

"""
Training Script for Hybrid EO-SAR Change Detection
"""

import os
import json
import torch

from tqdm import tqdm
from torch.amp import autocast, GradScaler

from models import HybridEOSARChangeDetector
from dataset import build_dataloaders
from losses import HybridLoss
from utils import *


# =============================================================================
# CONFIG
# =============================================================================

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_ROOT = 'Dataset'

BATCH_SIZE = 4

NUM_EPOCHS = 12

LR = 1e-4

WEIGHT_DECAY = 1e-4

GRAD_CLIP = 1.0

CKPT_DIR = 'checkpoints'

LOG_DIR = 'logs'

os.makedirs(CKPT_DIR, exist_ok=True)
os.makedirs(LOG_DIR, exist_ok=True)


# =============================================================================
# BUILD DATA
# =============================================================================

train_loader, val_loader = build_dataloaders(
    DATA_ROOT,
    batch_size=BATCH_SIZE
)


# =============================================================================
# MODEL
# =============================================================================

model = HybridEOSARChangeDetector().to(DEVICE)

model.freeze_encoders_early()

criterion = HybridLoss()

optimizer = torch.optim.AdamW(
    filter(lambda p: p.requires_grad, model.parameters()),
    lr=LR,
    weight_decay=WEIGHT_DECAY
)

scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer,
    mode='max',
    factor=0.5,
    patience=2
)

scaler = GradScaler('cuda')


# =============================================================================
# TRAIN LOOP
# =============================================================================

history = {
    'train_loss': [],
    'val_loss': [],
    'val_iou': [],
    'val_f1': []
}

best_iou = 0
best_f1 = 0

for epoch in range(NUM_EPOCHS):

    if epoch == 5:

        model.unfreeze_encoders()

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=LR * 0.1,
            weight_decay=WEIGHT_DECAY
        )

    print(f'\nEpoch [{epoch+1}/{NUM_EPOCHS}]')

    # =========================================================================
    # TRAIN
    # =========================================================================

    model.train()

    train_metrics = MetricsCalculator()

    total_train_loss = 0

    for eo, sar, mask in tqdm(train_loader):

        eo = eo.to(DEVICE)
        sar = sar.to(DEVICE)
        mask = mask.to(DEVICE)

        optimizer.zero_grad()

        with autocast(device_type='cuda'):

            logits = model(eo, sar)

            loss, loss_components = criterion(logits, mask)

        scaler.scale(loss).backward()

        scaler.unscale_(optimizer)

        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            GRAD_CLIP
        )

        scaler.step(optimizer)

        scaler.update()

        total_train_loss += loss.item()

        train_metrics.update(
            logits.detach(),
            mask.detach()
        )

    train_m = train_metrics.compute()

    avg_train_loss = total_train_loss / len(train_loader)

    # =========================================================================
    # VALIDATION
    # =========================================================================

    model.eval()

    val_metrics = MetricsCalculator()

    total_val_loss = 0

    with torch.no_grad():

        for eo, sar, mask in tqdm(val_loader):

            eo = eo.to(DEVICE)
            sar = sar.to(DEVICE)
            mask = mask.to(DEVICE)

            with autocast(device_type='cuda'):

                logits = model(eo, sar)

                loss, loss_components = criterion(logits, mask)

            total_val_loss += loss.item()

            val_metrics.update(logits, mask)

    val_m = val_metrics.compute()

    avg_val_loss = total_val_loss / len(val_loader)

    scheduler.step(val_m['IoU'])

    print(
        f'[Train] Loss: {avg_train_loss:.4f} | '
        f'IoU: {train_m["IoU"]:.4f} | '
        f'F1: {train_m["F1"]:.4f}'
    )

    print(
        f'[Val] Loss: {avg_val_loss:.4f} | '
        f'IoU: {val_m["IoU"]:.4f} | '
        f'F1: {val_m["F1"]:.4f}'
    )

    history['train_loss'].append(avg_train_loss)
    history['val_loss'].append(avg_val_loss)
    history['val_iou'].append(val_m['IoU'])
    history['val_f1'].append(val_m['F1'])

    with open(os.path.join(LOG_DIR, 'history.json'), 'w') as f:
        json.dump(history, f)

    if val_m['IoU'] > best_iou:

        best_iou = val_m['IoU']

        save_checkpoint({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_iou': best_iou,
            'best_f1': best_f1
        }, os.path.join(CKPT_DIR, 'best_iou.pth'))

    if val_m['F1'] > best_f1:

        best_f1 = val_m['F1']

        save_checkpoint({
            'epoch': epoch,
            'model_state': model.state_dict(),
            'optimizer_state': optimizer.state_dict(),
            'scheduler_state': scheduler.state_dict(),
            'best_iou': best_iou,
            'best_f1': best_f1
        }, os.path.join(CKPT_DIR, 'best_f1.pth'))

plot_training_curves(history, 'visualizations')