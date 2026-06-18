"""Otsu-based dynamic thresholding for segmentation metrics and inference."""

import numpy as np
import torch


def otsu_threshold_1d(values: np.ndarray) -> float:
    """Compute Otsu threshold on values in [0, 1]. Returns threshold in [0, 1]."""
    if values.size == 0:
        return 0.5

    hist, _ = np.histogram(values, bins=256, range=(0.0, 1.0))
    total = float(values.size)
    sum_total = np.sum(np.arange(256, dtype=np.float64) * hist)

    sum_bg = 0.0
    weight_bg = 0.0
    max_variance = -1.0
    best_thresh = 128

    for i in range(256):
        weight_bg += hist[i]
        if weight_bg == 0:
            continue
        weight_fg = total - weight_bg
        if weight_fg == 0:
            break

        sum_bg += i * hist[i]
        mean_bg = sum_bg / weight_bg
        mean_fg = (sum_total - sum_bg) / weight_fg
        variance = weight_bg * weight_fg * (mean_bg - mean_fg) ** 2
        if variance > max_variance:
            max_variance = variance
            best_thresh = i

    return best_thresh / 255.0


def dynamic_otsu_threshold(
    probs: np.ndarray,
    min_activation: float = 0.01,
    min_samples: int = 100,
    lower_clamp: float = 0.05,
    upper_clamp: float = 0.65,
    fallback: float = 0.5,
) -> float:
    """Pick an Otsu threshold from a probability map, ignoring near-zero background."""
    flat = probs.ravel()
    active = flat[flat > min_activation]
    if active.size < min_samples:
        return fallback
    thresh = otsu_threshold_1d(active)
    return float(np.clip(thresh, lower_clamp, upper_clamp))


def otsu_threshold_tensor(
    probs: torch.Tensor,
    min_activation: float = 0.01,
    lower_clamp: float = 0.05,
    upper_clamp: float = 0.65,
    fallback: float = 0.5,
) -> float:
    """Batch-level Otsu threshold from a (B, 1, H, W) or (B, H, W) probability tensor."""
    if probs.dim() == 4:
        probs = probs.squeeze(1)
    probs_np = probs.detach().float().cpu().numpy()
    return dynamic_otsu_threshold(
        probs_np,
        min_activation=min_activation,
        lower_clamp=lower_clamp,
        upper_clamp=upper_clamp,
        fallback=fallback,
    )


def adaptive_threshold_blocks(
    prob_map: np.ndarray,
    block_size: int = 512,
    min_block_max: float = 0.08,
    otsu_lo: float = 0.05,
    otsu_hi: float = 0.65,
) -> np.ndarray:
    """Apply block-wise Otsu thresholding on a full-scene probability map."""
    h, w = prob_map.shape
    binary = np.zeros((h, w), dtype=np.uint8)

    for y0 in range(0, h, block_size):
        for x0 in range(0, w, block_size):
            y1 = min(y0 + block_size, h)
            x1 = min(x0 + block_size, w)
            block = prob_map[y0:y1, x0:x1]

            if block.max() < min_block_max:
                continue

            thresh = dynamic_otsu_threshold(
                block,
                min_activation=0.01,
                lower_clamp=otsu_lo,
                upper_clamp=otsu_hi,
            )
            binary[y0:y1, x0:x1] = (block >= thresh).astype(np.uint8)

    return binary
