"""
Loss functions for binary change detection.

HybridLoss = BCE_weight * BCEWithLogitsLoss
           + Dice_weight * DiceLoss
           + Focal_weight * FocalLoss

All components accept raw logits (no sigmoid in model forward).
BCEWithLogitsLoss: numerically stable (fused sigmoid + BCE).
DiceLoss:          receives sigmoid(logits) probabilities.
FocalLoss:         AMP-safe, operates on logits directly.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DiceLoss(nn.Module):
    """
    Soft Dice loss for binary segmentation.
    Expects sigmoid-activated probabilities in [0, 1].
    """
    def __init__(self, smooth: float = 1.0):
        super().__init__()
        self.smooth = smooth

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred   = pred.contiguous().view(-1)
        target = target.contiguous().view(-1).float()
        intersection = (pred * target).sum()
        dice = (2.0 * intersection + self.smooth) / \
               (pred.sum() + target.sum() + self.smooth)
        return 1.0 - dice


class FocalLoss(nn.Module):
    """
    AMP-safe focal loss operating on raw logits.
    Uses binary_cross_entropy_with_logits internally to avoid precision issues.

    Args:
        gamma: focusing parameter (default 2.0)
        alpha: class weighting factor (default 0.25)
    """
    def __init__(self, gamma: float = 2.0, alpha: float = 0.25):
        super().__init__()
        self.gamma = gamma
        self.alpha = alpha

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = logits.contiguous().view(-1)
        target = target.contiguous().view(-1).float()

        bce = F.binary_cross_entropy_with_logits(logits, target, reduction='none')
        probs = torch.sigmoid(logits)
        pt    = torch.where(target == 1, probs, 1 - probs)
        focal = self.alpha * (1 - pt) ** self.gamma * bce
        return focal.mean()


class HybridLoss(nn.Module):
    """
    Combined loss for change detection under class imbalance.

        L = bce_w * BCE + dice_w * Dice + focal_w * Focal

    All three components accept raw logits.

    Args:
        bce_w:   weight for BCEWithLogitsLoss (default 0.4)
        dice_w:  weight for DiceLoss          (default 0.4)
        focal_w: weight for FocalLoss         (default 0.2)
        gamma:   focal loss focusing factor   (default 2.0)

    Returns:
        total_loss (scalar), component_dict {'bce', 'dice', 'focal'}
    """
    def __init__(
        self,
        bce_w:   float = 0.4,
        dice_w:  float = 0.4,
        focal_w: float = 0.2,
        gamma:   float = 2.0,
    ):
        super().__init__()
        self.bce_w   = bce_w
        self.dice_w  = dice_w
        self.focal_w = focal_w
        self.bce     = nn.BCEWithLogitsLoss()
        self.dice    = DiceLoss()
        self.focal   = FocalLoss(gamma=gamma)

    def forward(self, logits: torch.Tensor, target: torch.Tensor):
        target = target.float()
        l_bce  = self.bce(logits, target)
        probs  = torch.sigmoid(logits)
        l_dice = self.dice(probs, target)
        l_focal = self.focal(logits, target)
        total  = self.bce_w * l_bce + self.dice_w * l_dice + self.focal_w * l_focal
        return total, {
            'bce':   l_bce.item(),
            'dice':  l_dice.item(),
            'focal': l_focal.item(),
        }