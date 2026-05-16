# src/inference.py

"""
Inference Script for EO-SAR Change Detection

Loads a trained model checkpoint and runs prediction on a single
pre-event EO + post-event SAR image pair. Outputs a binary change mask
and an overlay visualisation.
"""

import os
import argparse

import numpy as np
import torch
import matplotlib.pyplot as plt
import rasterio

from models import HybridEOSARChangeDetector
from dataset import preprocess_sar_numpy, EO_MEAN, EO_STD
from utils import load_checkpoint


DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'


def load_tif(path: str) -> np.ndarray:
    """Load a GeoTIFF as a numpy array (H, W, C) or (H, W)."""
    with rasterio.open(path) as src:
        data = src.read()
    if data.shape[0] == 1:
        return data[0]
    return data.transpose(1, 2, 0)


def prepare_eo(eo: np.ndarray) -> torch.Tensor:
    """Normalise EO image and convert to tensor (1, 3, H, W)."""
    eo = eo.astype(np.float32)
    if eo.max() > 1.0:
        eo = eo / 255.0
    eo = (eo - EO_MEAN) / EO_STD
    tensor = torch.from_numpy(eo.transpose(2, 0, 1)).unsqueeze(0).float()
    return tensor


def prepare_sar(sar: np.ndarray) -> torch.Tensor:
    """Preprocess SAR image and convert to tensor (1, 1, H, W)."""
    sar = preprocess_sar_numpy(sar.astype(np.float32))
    tensor = torch.from_numpy(sar[None, None]).float()
    return tensor


def sliding_window_inference(
    model: torch.nn.Module,
    eo_tensor: torch.Tensor,
    sar_tensor: torch.Tensor,
    patch_size: int = 256,
    stride: int = 128,
) -> np.ndarray:
    """
    Run inference with sliding window to handle large images.
    Returns a probability map (H, W) in [0, 1].
    """
    _, _, H, W = eo_tensor.shape

    # Pad to be divisible by patch_size
    pad_h = (patch_size - H % patch_size) % patch_size
    pad_w = (patch_size - W % patch_size) % patch_size
    eo_tensor = torch.nn.functional.pad(eo_tensor, (0, pad_w, 0, pad_h))
    sar_tensor = torch.nn.functional.pad(sar_tensor, (0, pad_w, 0, pad_h))

    _, _, Hp, Wp = eo_tensor.shape
    prob_map = torch.zeros(1, 1, Hp, Wp, device=DEVICE)
    count_map = torch.zeros(1, 1, Hp, Wp, device=DEVICE)

    model.eval()
    with torch.no_grad():
        for y in range(0, Hp - patch_size + 1, stride):
            for x in range(0, Wp - patch_size + 1, stride):
                eo_patch = eo_tensor[:, :, y:y+patch_size, x:x+patch_size].to(DEVICE)
                sar_patch = sar_tensor[:, :, y:y+patch_size, x:x+patch_size].to(DEVICE)

                logits = model(eo_patch, sar_patch)
                probs = torch.sigmoid(logits)

                prob_map[:, :, y:y+patch_size, x:x+patch_size] += probs
                count_map[:, :, y:y+patch_size, x:x+patch_size] += 1

    prob_map = prob_map / count_map.clamp(min=1)
    prob_map = prob_map[0, 0, :H, :W].cpu().numpy()
    return prob_map


def visualise_result(
    eo: np.ndarray,
    sar: np.ndarray,
    pred_mask: np.ndarray,
    save_path: str,
    gt_mask: np.ndarray = None,
):
    """Save a side-by-side visualisation of input, prediction, and optional GT."""
    n_cols = 4 if gt_mask is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))

    # EO image
    eo_vis = eo.astype(np.float32)
    if eo_vis.max() > 1.0:
        eo_vis = eo_vis / 255.0
    eo_vis = np.clip(eo_vis, 0, 1)
    axes[0].imshow(eo_vis)
    axes[0].set_title('Pre-event EO')
    axes[0].axis('off')

    # SAR image
    axes[1].imshow(sar, cmap='gray')
    axes[1].set_title('Post-event SAR')
    axes[1].axis('off')

    # Prediction
    axes[2].imshow(pred_mask, cmap='Reds', vmin=0, vmax=1)
    axes[2].set_title('Predicted Change')
    axes[2].axis('off')

    # Ground truth (optional)
    if gt_mask is not None:
        axes[3].imshow(gt_mask, cmap='Reds', vmin=0, vmax=1)
        axes[3].set_title('Ground Truth')
        axes[3].axis('off')

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f'✅ Visualisation saved → {save_path}')


def main():
    parser = argparse.ArgumentParser(description='EO-SAR Change Detection Inference')
    parser.add_argument('--eo', type=str, required=True,
                        help='Path to pre-event EO GeoTIFF')
    parser.add_argument('--sar', type=str, required=True,
                        help='Path to post-event SAR GeoTIFF')
    parser.add_argument('--checkpoint', type=str, default='checkpoints/best_iou.pth',
                        help='Path to model checkpoint')
    parser.add_argument('--output-dir', type=str, default='predictions',
                        help='Directory to save predictions')
    parser.add_argument('--patch-size', type=int, default=256,
                        help='Patch size for sliding window inference')
    parser.add_argument('--stride', type=int, default=128,
                        help='Stride for sliding window (smaller = more overlap)')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Binarisation threshold for change mask')
    parser.add_argument('--gt', type=str, default=None,
                        help='Optional ground truth mask for comparison')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    # Load model
    print(f'Loading model from {args.checkpoint}...')
    model = HybridEOSARChangeDetector().to(DEVICE)
    load_checkpoint(args.checkpoint, model)

    # Load images
    print('Loading images...')
    eo_raw = load_tif(args.eo)
    sar_raw = load_tif(args.sar)

    eo_tensor = prepare_eo(eo_raw)
    sar_tensor = prepare_sar(sar_raw)

    # Run inference
    print('Running inference...')
    prob_map = sliding_window_inference(
        model, eo_tensor, sar_tensor,
        patch_size=args.patch_size,
        stride=args.stride,
    )

    # Binarise
    binary_mask = (prob_map > args.threshold).astype(np.uint8)

    # Save outputs
    base_name = os.path.splitext(os.path.basename(args.eo))[0]

    np.save(os.path.join(args.output_dir, f'{base_name}_prob.npy'), prob_map)
    np.save(os.path.join(args.output_dir, f'{base_name}_mask.npy'), binary_mask)
    print(f'✅ Probability map and binary mask saved to {args.output_dir}/')

    # Optional GT
    gt_mask = None
    if args.gt is not None:
        from dataset import remap_labels
        gt_mask = remap_labels(load_tif(args.gt).astype(np.uint8))

    # Visualise
    visualise_result(
        eo_raw, sar_raw, prob_map,
        save_path=os.path.join(args.output_dir, f'{base_name}_prediction.png'),
        gt_mask=gt_mask,
    )

    # Print stats
    change_pct = binary_mask.sum() / binary_mask.size * 100
    print(f'\n📊 Change Statistics:')
    print(f'   Changed pixels:   {binary_mask.sum():,} / {binary_mask.size:,}')
    print(f'   Change coverage:  {change_pct:.2f}%')


if __name__ == '__main__':
    main()
