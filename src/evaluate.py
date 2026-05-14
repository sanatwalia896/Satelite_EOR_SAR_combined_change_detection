# src/evaluate.py

"""
Evaluation Script for EO-SAR Change Detection
"""

import torch

from tqdm import tqdm
from torch.amp import autocast

from models import HybridEOSARChangeDetector
from dataset import build_dataloaders
from losses import HybridLoss
from utils import MetricsCalculator, load_checkpoint


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

DATA_ROOT = 'Dataset'


def main():

    test_loader = build_dataloaders(
        DATA_ROOT,
        batch_size=4
    )[1]

    model = HybridEOSARChangeDetector().to(DEVICE)

    load_checkpoint(
        'checkpoints/best_iou.pth',
        model
    )

    criterion = HybridLoss()

    model.eval()

    metrics = MetricsCalculator()

    total_loss = 0

    with torch.no_grad():

        for eo, sar, mask in tqdm(test_loader):

            eo = eo.to(DEVICE)
            sar = sar.to(DEVICE)
            mask = mask.to(DEVICE)

            with autocast(device_type=DEVICE):

                logits = model(eo, sar)

                loss, loss_components = criterion(logits, mask)

            total_loss += loss.item()

            metrics.update(logits, mask)


    avg_loss = total_loss / len(test_loader)

    m = metrics.compute()

    print('\nTEST RESULTS')
    print('=' * 50)
    print(f'Loss:      {avg_loss:.4f}')
    print(f'IoU:       {m["IoU"]:.4f}')
    print(f'F1 Score:  {m["F1"]:.4f}')
    print(f'Precision: {m["Precision"]:.4f}')
    print(f'Recall:    {m["Recall"]:.4f}')


if __name__ == '__main__':
    main()