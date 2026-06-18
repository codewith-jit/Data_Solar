"""Dense CRF-style refinement for probability maps (block-wise for large scenes)."""

import numpy as np
from scipy.ndimage import gaussian_filter

try:
    import pydensecrf.densecrf as dcrf
    from pydensecrf.utils import unary_from_softmax

    _HAS_DCRF = True
except ImportError:
    _HAS_DCRF = False


def _crf_pydensecrf(probs_hw: np.ndarray, rgb_hw: np.ndarray, n_iters: int = 5) -> np.ndarray:
    h, w = probs_hw.shape
    probs_hw = np.clip(probs_hw.astype(np.float32), 1e-6, 1.0 - 1e-6)
    softmax = np.stack([1.0 - probs_hw, probs_hw], axis=0)

    unary = unary_from_softmax(softmax)
    crf = dcrf.DenseCRF2D(w, h, 2)
    crf.setUnaryEnergy(unary)
    crf.addPairwiseGaussian(sxy=3, compat=3)
    crf.addPairwiseBilateral(sxy=50, srgb=13, rgbim=np.ascontiguousarray(rgb_hw), compat=10)

    q = crf.inference(n_iters)
    return np.array(q)[1].reshape(h, w).astype(np.float32)


def _crf_mean_field(probs_hw: np.ndarray, rgb_hw: np.ndarray, n_iters: int = 5) -> np.ndarray:
    """
    Mean-field approximation to dense CRF (pure numpy/scipy, Windows-friendly).
    Sharpens boundaries using spatial + color bilateral messages.
    """
    rgb = rgb_hw.astype(np.float32) / 255.0
    unary = np.clip(probs_hw.astype(np.float32), 1e-6, 1.0 - 1e-6)
    q = unary.copy()

    for _ in range(n_iters):
        msg_spatial = gaussian_filter(q, sigma=1.5, mode="nearest")
        rgb_blur = gaussian_filter(rgb, sigma=1.5, mode="nearest")
        color_dist = np.sum((rgb - rgb_blur) ** 2, axis=-1)
        edge_weight = np.exp(-color_dist / 0.018)
        msg_bilateral = gaussian_filter(q * edge_weight, sigma=2.0, mode="nearest")
        q = 0.55 * unary + 0.25 * msg_spatial + 0.20 * msg_bilateral
        q = np.clip(q, 0.0, 1.0)

    return q.astype(np.float32)


def _crf_single_block(probs_hw: np.ndarray, rgb_hw: np.ndarray, n_iters: int = 5) -> np.ndarray:
    if rgb_hw.dtype != np.uint8:
        rgb_u8 = np.clip(rgb_hw * 255.0, 0, 255).astype(np.uint8)
    else:
        rgb_u8 = rgb_hw

    if _HAS_DCRF:
        return _crf_pydensecrf(probs_hw, rgb_u8, n_iters=n_iters)
    return _crf_mean_field(probs_hw, rgb_u8, n_iters=n_iters)


def refine_probabilities_crf(
    prob_map: np.ndarray,
    rgb_image: np.ndarray,
    block_size: int = 512,
    overlap: int = 128,
    n_iters: int = 5,
) -> np.ndarray:
    """
    Refine a full-scene probability map with block-wise dense CRF.

    prob_map: HxW float32 in [0, 1]
    rgb_image: HxW x 3 float in [0, 1] or uint8
    """
    h, w = prob_map.shape
    if rgb_image.shape[:2] != (h, w):
        raise ValueError("RGB image and probability map must share spatial dimensions.")

    refined = np.zeros((h, w), dtype=np.float32)
    weight = np.zeros((h, w), dtype=np.float32)
    step = max(block_size - overlap, 1)

    for y0 in range(0, h, step):
        for x0 in range(0, w, step):
            y1 = min(y0 + block_size, h)
            x1 = min(x0 + block_size, w)
            prob_block = prob_map[y0:y1, x0:x1]
            rgb_block = rgb_image[y0:y1, x0:x1]

            if prob_block.max() < 0.02:
                continue

            block_refined = _crf_single_block(prob_block, rgb_block, n_iters=n_iters)
            refined[y0:y1, x0:x1] += block_refined
            weight[y0:y1, x0:x1] += 1.0

    out = prob_map.copy()
    active = weight > 0
    out[active] = refined[active] / weight[active]
    return out
