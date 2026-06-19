import argparse
import os

import numpy as np
import rasterio
import torch
from rasterio.windows import Window
from scipy.ndimage import binary_closing, binary_fill_holes, generate_binary_structure, iterate_structure, label
from tqdm import tqdm

from model import SolarSegFormer
from postprocess import refine_probabilities_crf, _HAS_DCRF
from thresholding import adaptive_threshold_blocks

# =====================================================================
# CONFIGURATION
# =====================================================================
WINDOW_SIZE = 512
STRIDE = 384  # 25% overlap — fast inference; cosine blending still suppresses seam artifacts
USE_BANDS = [1, 2, 3]
CHECKPOINT_PATH = "best_segformer.pth"
OUTPUT_PATH = "segformer_prediction.tif"
DATA_DIR = os.path.dirname(os.path.abspath(__file__))
BLOCK_SIZE = 512
MIN_BLOCK_MAX_PROB = 0.08
OTSU_LOWER_CLAMP = 0.05
OTSU_UPPER_CLAMP = 0.65
MIN_COMPONENT_AREA = 2500
MORPH_CLOSE_RADIUS = 2
USE_TTA = True
USE_CRF = True
CRF_BLOCK_SIZE = 512
CRF_OVERLAP = 128
CRF_ITERS = 5
# =====================================================================


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU is required for inference.")
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    return device


def get_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def get_cosine_window(window_size: int) -> np.ndarray:
    taper = np.sin(np.pi * np.arange(window_size) / (window_size - 1))
    return np.outer(taper, taper).astype(np.float32)


def filter_small_components(binary_mask: np.ndarray, min_area: int) -> np.ndarray:
    labeled, num_features = label(binary_mask)
    component_sizes = np.bincount(labeled.ravel())
    keep_labels = set(np.where(component_sizes >= min_area)[0]) - {0}
    return np.isin(labeled, list(keep_labels)).astype(np.uint8)


def is_scene_tiff(path: str) -> bool:
    name = os.path.basename(path).lower()
    if not name.endswith(".tif"):
        return False
    skip_tokens = ("mask", "prediction", "probabilities", "aux.xml")
    return not any(token in name for token in skip_tokens)


def resolve_folder_path(folder_arg: str) -> str:
    """Resolve a folder name or path relative to the project root."""
    if os.path.isdir(folder_arg):
        return os.path.abspath(folder_arg)

    candidate = os.path.join(DATA_DIR, folder_arg)
    if os.path.isdir(candidate):
        return candidate

    raise FileNotFoundError(
        f"Folder not found: '{folder_arg}'. "
        f"Expected a subdirectory of {DATA_DIR} (e.g. C2CMX051926PS044378_..._ort.tif.aux)."
    )


def find_scene_image_in_folder(folder_path: str) -> str:
    """Pick the main satellite TIFF inside a scene folder."""
    tifs = sorted(
        os.path.join(folder_path, name)
        for name in os.listdir(folder_path)
        if is_scene_tiff(os.path.join(folder_path, name))
    )
    if not tifs:
        raise FileNotFoundError(f"No scene .tif found in folder: {folder_path}")

    folder_base = os.path.basename(folder_path).lower().replace(".aux", "")
    for tif_path in tifs:
        if os.path.splitext(os.path.basename(tif_path))[0].lower() in folder_base:
            return tif_path

    # Prefer the largest file (main ortho scene vs smaller sidecar tiles).
    return max(tifs, key=os.path.getsize)


def default_output_path(folder_path: str | None, image_path: str) -> str:
    if folder_path:
        base = os.path.basename(folder_path.rstrip("\\/"))
        for suffix in (".tif.aux", ".tif"):
            if base.lower().endswith(suffix):
                base = base[: -len(suffix)]
                break
        return os.path.join(DATA_DIR, f"{base}_segformer_prediction.tif")
    stem = os.path.splitext(os.path.basename(image_path))[0]
    return os.path.join(DATA_DIR, f"{stem}_segformer_prediction.tif")


def load_model(model_path: str, device: torch.device) -> SolarSegFormer:
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Checkpoint not found: {model_path}")

    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    backbone = checkpoint.get("backbone", "mit-b3")
    model = SolarSegFormer(backbone=backbone, pretrained=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()
    return model, backbone, checkpoint


def predict_tile(model, tile_tensor: torch.Tensor, amp_dtype: torch.dtype) -> np.ndarray:
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        logits = model(tile_tensor)
        return torch.sigmoid(logits).squeeze().float().cpu().numpy()


def predict_tile_tta(model, tile_tensor: torch.Tensor, amp_dtype: torch.dtype) -> np.ndarray:
    """Average predictions over flips (4x TTA)."""
    augments = (
        (lambda t: t, lambda p: p),
        (lambda t: torch.flip(t, dims=[3]), lambda p: np.flip(p, axis=1)),
        (lambda t: torch.flip(t, dims=[2]), lambda p: np.flip(p, axis=0)),
        (lambda t: torch.flip(t, dims=[2, 3]), lambda p: np.flip(np.flip(p, axis=0), axis=1)),
    )
    probs_list = []
    for augment, invert in augments:
        aug_tile = augment(tile_tensor)
        probs = predict_tile(model, aug_tile, amp_dtype)
        probs_list.append(invert(probs))
    return np.mean(probs_list, axis=0).astype(np.float32)


def run_inference(
    image_path: str,
    model_path: str,
    output_path: str,
    use_tta: bool = USE_TTA,
    use_crf: bool = USE_CRF,
    stride: int = STRIDE,
):
    print("\n" + "=" * 72)
    print("Solar Panel Segmentation — SegFormer + TTA + Overlap + CRF + Otsu")
    print("=" * 72)
    print(f"Image : {os.path.basename(image_path)}")
    print(f"Model : {model_path}")
    print(f"TTA   : {use_tta} | Stride: {stride} | CRF: {use_crf} ({'pydensecrf' if _HAS_DCRF else 'mean-field'})")

    device = require_cuda()
    amp_dtype = get_amp_dtype(device)
    print(f"Device: {torch.cuda.get_device_name(0)} | AMP: {amp_dtype}")

    model, backbone, checkpoint = load_model(model_path, device)
    print(f"Loaded SegFormer ({backbone}) from epoch {checkpoint.get('epoch', '?')}")
    print(f"Checkpoint Val IoU: {checkpoint.get('val_iou', 0):.4f}")

    with rasterio.open(image_path) as src:
        width = src.width
        height = src.height
        profile = src.profile.copy()
        print(f"Image size: {width} x {height}")

        pred_accum = np.zeros((height, width), dtype=np.float32)
        weight_accum = np.zeros((height, width), dtype=np.float32)
        rgb_accum = np.zeros((height, width, 3), dtype=np.float32)
        blend_window = get_cosine_window(WINDOW_SIZE)

        y_coords = sorted(set(range(0, max(1, height - WINDOW_SIZE), stride)) | {max(0, height - WINDOW_SIZE)})
        x_coords = sorted(set(range(0, max(1, width - WINDOW_SIZE), stride)) | {max(0, width - WINDOW_SIZE)})
        total_steps = len(y_coords) * len(x_coords)
        predict_fn = predict_tile_tta if use_tta else predict_tile

        print(f"\n[Phase 1] Sliding-window inference ({WINDOW_SIZE}px window, stride {stride}, TTA={use_tta})...")
        with torch.no_grad():
            with tqdm(total=total_steps, desc="Window inference") as pbar:
                for y in y_coords:
                    for x in x_coords:
                        window = Window(x, y, WINDOW_SIZE, WINDOW_SIZE)
                        tile = src.read(USE_BANDS, window=window).astype(np.float32)
                        tile_norm = np.clip(tile / 2047.0, 0.0, 1.0)
                        tile_tensor = torch.from_numpy(tile_norm).unsqueeze(0).to(device)

                        probs = predict_fn(model, tile_tensor, amp_dtype)

                        pred_accum[y : y + WINDOW_SIZE, x : x + WINDOW_SIZE] += probs * blend_window
                        weight_accum[y : y + WINDOW_SIZE, x : x + WINDOW_SIZE] += blend_window
                        rgb_tile = np.transpose(tile_norm, (1, 2, 0))
                        rgb_accum[y : y + WINDOW_SIZE, x : x + WINDOW_SIZE] += rgb_tile * blend_window[..., np.newaxis]
                        pbar.update(1)

        final_probs = pred_accum / (weight_accum + 1e-6)
        rgb_image = rgb_accum / (weight_accum[..., np.newaxis] + 1e-6)
        print(
            f"Probability map: min={final_probs.min():.4f} max={final_probs.max():.4f} "
            f"mean={final_probs.mean():.4f}"
        )

        prob_path = output_path.replace(".tif", "_probabilities.tif")
        prob_profile = profile.copy()
        prob_profile.update({"count": 1, "dtype": "float32", "nodata": 0, "compress": "lzw"})
        print(f"Saving probability map: {prob_path}")
        with rasterio.open(prob_path, "w", **prob_profile) as dst:
            dst.write(final_probs, 1)

        if use_crf:
            print(f"\n[Phase 2] Dense CRF refinement ({CRF_BLOCK_SIZE}px blocks, overlap {CRF_OVERLAP})...")
            pre_crf_mean = float(final_probs.mean())
            final_probs = refine_probabilities_crf(
                final_probs,
                rgb_image,
                block_size=CRF_BLOCK_SIZE,
                overlap=CRF_OVERLAP,
                n_iters=CRF_ITERS,
            )
            print(
                f"CRF refined probability map: min={final_probs.min():.4f} max={final_probs.max():.4f} "
                f"mean={final_probs.mean():.4f} (was {pre_crf_mean:.4f})"
            )
            crf_prob_path = output_path.replace(".tif", "_crf_probabilities.tif")
            print(f"Saving CRF probability map: {crf_prob_path}")
            with rasterio.open(crf_prob_path, "w", **prob_profile) as dst:
                dst.write(final_probs, 1)

        phase_otsu = 3 if use_crf else 2
        print(f"\n[Phase {phase_otsu}] Block-wise Otsu thresholding ({BLOCK_SIZE}px blocks)...")
        binary_mask = adaptive_threshold_blocks(
            final_probs,
            block_size=BLOCK_SIZE,
            min_block_max=MIN_BLOCK_MAX_PROB,
            otsu_lo=OTSU_LOWER_CLAMP,
            otsu_hi=OTSU_UPPER_CLAMP,
        )
        raw_positive = int(binary_mask.sum())
        print(f"Raw positives: {raw_positive:,} ({100 * raw_positive / binary_mask.size:.4f}%)")

        phase_post = phase_otsu + 1
        print(f"\n[Phase {phase_post}] Post-processing...")
        binary_mask = binary_fill_holes(binary_mask).astype(np.uint8)
        if MORPH_CLOSE_RADIUS > 0:
            struct = generate_binary_structure(2, 1)
            kernel = iterate_structure(struct, MORPH_CLOSE_RADIUS)
            binary_mask = binary_closing(binary_mask.astype(bool), structure=kernel).astype(np.uint8)
        binary_mask = filter_small_components(binary_mask, MIN_COMPONENT_AREA)

        profile.update({"count": 1, "dtype": "uint8", "nodata": 0, "compress": "lzw"})
        print(f"\nSaving prediction mask: {output_path}")
        with rasterio.open(output_path, "w", **profile) as dst:
            dst.write(binary_mask, 1)

    total_pos = int(binary_mask.sum())
    print(f"\nDone. Positive pixels: {total_pos:,} / {binary_mask.size:,} ({100 * total_pos / binary_mask.size:.2f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="SegFormer solar panel inference with window + Otsu",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Examples:\n"
            "  python inference.py --folder C2CMX051926PS044378_0201_051926_02112025NTR_001_DQ_ort.tif.aux\n"
            "  python inference.py C2CMX049102PS041192_0201_049102_30042025NTR_001_DQ_ort.tif\n"
            "  python inference.py --image path/to/scene.tif --output my_prediction.tif"
        ),
    )
    parser.add_argument(
        "folder",
        nargs="?",
        default=None,
        help="Scene folder name under the project root (e.g. C2CMX051926..._ort.tif.aux)",
    )
    parser.add_argument(
        "--folder",
        dest="folder_flag",
        type=str,
        default=None,
        help="Same as positional folder argument",
    )
    parser.add_argument("--image", type=str, default=None, help="Direct path to input .tif (overrides --folder)")
    parser.add_argument("--model", type=str, default=CHECKPOINT_PATH)
    parser.add_argument("--output", type=str, default=None, help="Output mask path (.tif)")
    parser.add_argument("--stride", type=int, default=STRIDE, help="Sliding-window stride (default: 384, 25%% overlap)")
    parser.add_argument("--no-tta", action="store_true", help="Disable test-time augmentation")
    parser.add_argument("--no-crf", action="store_true", help="Disable dense CRF boundary refinement")
    args = parser.parse_args()

    folder_arg = args.folder_flag or args.folder
    folder_path = None
    image_path = args.image

    if image_path is None:
        if folder_arg is None:
            parser.error("Provide a scene folder name or --image <path_to_tiff>")
        folder_path = resolve_folder_path(folder_arg)
        image_path = find_scene_image_in_folder(folder_path)
        print(f"Folder: {folder_path}")
        print(f"Resolved scene image: {image_path}")
    elif not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")

    output_path = args.output or default_output_path(folder_path, image_path)
    run_inference(
        image_path,
        args.model,
        output_path,
        use_tta=not args.no_tta,
        use_crf=not args.no_crf,
        stride=args.stride,
    )
