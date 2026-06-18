import json
import os
import random
import shutil
import glob
import numpy as np
import rasterio
from rasterio.windows import Window
from rasterio.enums import Resampling
from PIL import Image
from tqdm import tqdm

# =====================================================================
# CONFIGURATION
# =====================================================================
TILE_SIZE = 512
TRAIN_STRIDE = 128
SEED = 42
MAX_BLACK_RATIO = 0.90
OUTPUT_DIR = "dataset"
NEG_TO_POS_RATIO = 1.5
TRAIN_FRAC = 0.70
VAL_FRAC = 0.15
TEST_FRAC = 0.15
MIN_POSITIVE_PIXELS = 50
# =====================================================================

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_MASK_PAIRS = [
    {
        "folder": "C2CMX048980PS041076_0101_048980_22042025NTR_001_DQ_ort.tif.aux",
        "image": "C2CMX048980PS041076_0101_048980_22042025NTR_001_DQ_ort.tif",
        "mask": "solar_mask_1_DQ.tif",
    },
    {
        "folder": "C2CMX049102PS041192_0201_049102_30042025NTR_001_DQ_ort.tif",
        "image": "C2CMX049102PS041192_0201_049102_30042025NTR_001_DQ_ort.tif",
        "mask": "solar_mask_1_final.tif",
    },
    {
        "folder": "C2CMX052685PS045195_0201_052685_22122025NTR_003_DQ_sys.tif",
        "image": "C2CMX052685PS045195_0201_052685_22122025NTR_003_DQ_sys.tif",
        "mask": "solar_mask_6.tif",
    },
    {
        "folder": "C2CMX052867PS045392_0101_052867_03012026NTR_006_DQ_sys.tif",
        "image": "C2CMX052867PS045392_0101_052867_03012026NTR_006_DQ_sys.tif",
        "mask": "solar_mask_6.tif",
    },
]


def setup_directories():
    dataset_path = os.path.join(DATA_DIR, OUTPUT_DIR)
    if os.path.exists(dataset_path):
        print(f"Clearing existing dataset directory at {dataset_path}...")
        try:
            shutil.rmtree(dataset_path)
        except PermissionError:
            print("Warning: Could not fully clear dataset directory; files will be overwritten.")

    for split in ["train", "val", "test"]:
        for folder in ["images", "masks"]:
            os.makedirs(os.path.join(dataset_path, split, folder), exist_ok=True)


def binarize_mask(msk_data: np.ndarray) -> np.ndarray:
    return (msk_data > 0).astype(np.uint8)


def is_mostly_black(img_tile: np.ndarray) -> bool:
    is_black = np.all(img_tile == 0, axis=0)
    return float(np.mean(is_black)) > MAX_BLACK_RATIO


def read_tile_pair(img_src, msk_src, window: Window):
    img_tile = img_src.read(window=window)
    if is_mostly_black(img_tile):
        return None

    img_bounds = rasterio.windows.bounds(window, img_src.transform)
    msk_window = rasterio.windows.from_bounds(*img_bounds, msk_src.transform)
    msk_data = msk_src.read(
        1,
        window=msk_window,
        out_shape=(TILE_SIZE, TILE_SIZE),
        resampling=Resampling.nearest,
    )
    msk_binary = binarize_mask(msk_data)
    positive_pixels = int(msk_binary.sum())

    return {
        "img_data": img_tile,
        "mask_data": msk_binary,
        "positive_pixels": positive_pixels,
        "transform": rasterio.windows.transform(window, img_src.transform),
    }


def split_x_ranges(width: int):
  train_end = int(TRAIN_FRAC * width)
  val_end = int((TRAIN_FRAC + VAL_FRAC) * width)
  return train_end, val_end


def process_and_chip():
    random.seed(SEED)
    np.random.seed(SEED)
    setup_directories()

    train_pos_tiles = []
    train_neg_candidates = []
    val_tiles = []
    test_tiles = []

    print("Step 1: Chipping imagery with geographic train / val / test split...")
    for idx, pair in enumerate(IMAGE_MASK_PAIRS, 1):
        img_path = os.path.join(DATA_DIR, pair["folder"], pair["image"])
        msk_path = os.path.join(DATA_DIR, pair["folder"], pair["mask"])

        if not os.path.exists(img_path) or not os.path.exists(msk_path):
            print(f"Warning: Pair {idx} files not found. Skipping.")
            continue

        print(f"\nScanning pair {idx}: {pair['image']}...")
        with rasterio.open(img_path) as img_src, rasterio.open(msk_path) as msk_src:
            width = img_src.width
            height = img_src.height
            train_end, val_end = split_x_ranges(width)
            base_name = os.path.splitext(pair["image"])[0]

            for y in range(0, height - TILE_SIZE + 1, TILE_SIZE):
                for x in range(val_end, width - TILE_SIZE + 1, TILE_SIZE):
                    window = Window(x, y, TILE_SIZE, TILE_SIZE)
                    tile = read_tile_pair(img_src, msk_src, window)
                    if tile is None:
                        continue
                    test_tiles.append(
                        {
                            **tile,
                            "img_path": img_path,
                            "msk_path": msk_path,
                            "col_off": x,
                            "row_off": y,
                            "base_name": base_name,
                        }
                    )

                for x in range(train_end, val_end - TILE_SIZE + 1, TILE_SIZE):
                    window = Window(x, y, TILE_SIZE, TILE_SIZE)
                    tile = read_tile_pair(img_src, msk_src, window)
                    if tile is None:
                        continue
                    val_tiles.append(
                        {
                            **tile,
                            "img_path": img_path,
                            "msk_path": msk_path,
                            "col_off": x,
                            "row_off": y,
                            "base_name": base_name,
                        }
                    )

            for y in range(0, height - TILE_SIZE + 1, TRAIN_STRIDE):
                for x in range(0, train_end - TILE_SIZE + 1, TRAIN_STRIDE):
                    window = Window(x, y, TILE_SIZE, TILE_SIZE)
                    tile = read_tile_pair(img_src, msk_src, window)
                    if tile is None:
                        continue

                    entry = {
                        **tile,
                        "img_path": img_path,
                        "msk_path": msk_path,
                        "col_off": x,
                        "row_off": y,
                        "base_name": base_name,
                    }

                    if tile["positive_pixels"] >= MIN_POSITIVE_PIXELS:
                        train_pos_tiles.append(entry)
                    elif (y % TILE_SIZE == 0) and (x % TILE_SIZE == 0):
                        train_neg_candidates.append(entry)

    print("\nScan complete:")
    print(f"  Training POSITIVE tiles (stride {TRAIN_STRIDE}): {len(train_pos_tiles)}")
    print(f"  Training NEGATIVE candidates (stride {TILE_SIZE}): {len(train_neg_candidates)}")
    print(f"  Validation tiles: {len(val_tiles)}")
    print(f"  Test tiles: {len(test_tiles)}")

    num_neg_to_keep = int(len(train_pos_tiles) * NEG_TO_POS_RATIO)
    num_neg_to_keep = min(num_neg_to_keep, len(train_neg_candidates))
    selected_neg_tiles = random.sample(train_neg_candidates, num_neg_to_keep) if num_neg_to_keep > 0 else []
    train_tiles = train_pos_tiles + selected_neg_tiles
    random.shuffle(train_tiles)

    print(f"\nBalanced training set:")
    print(f"  Positive tiles kept: {len(train_pos_tiles)}")
    print(f"  Negative tiles sampled: {len(selected_neg_tiles)} (target ratio {NEG_TO_POS_RATIO}:1)")
    print(f"  Final training size: {len(train_tiles)}")

    stats = {
        "tile_size": TILE_SIZE,
        "neg_to_pos_ratio": NEG_TO_POS_RATIO,
        "splits": {},
    }

    first_pair = IMAGE_MASK_PAIRS[0]
    dummy_img = os.path.join(DATA_DIR, first_pair["folder"], first_pair["image"])
    with rasterio.open(dummy_img) as dummy_src:
        img_profile = dummy_src.profile.copy()

    for split_name, tile_list in [("train", train_tiles), ("val", val_tiles), ("test", test_tiles)]:
        pos_tiles = 0
        neg_tiles = 0
        white_pixels = 0
        black_pixels = 0

        print(f"\nWriting {split_name} split ({len(tile_list)} tiles)...")
        for tile in tqdm(tile_list, desc=f"Writing {split_name}"):
            has_solar = tile["positive_pixels"] >= MIN_POSITIVE_PIXELS
            if has_solar:
                pos_tiles += 1
            else:
                neg_tiles += 1

            white_pixels += tile["positive_pixels"]
            black_pixels += TILE_SIZE * TILE_SIZE - tile["positive_pixels"]

            col_off = tile["col_off"]
            row_off = tile["row_off"]
            img_profile.update(
                {
                    "height": TILE_SIZE,
                    "width": TILE_SIZE,
                    "transform": tile["transform"],
                }
            )

            out_img_name = f"{tile['base_name']}_tile_{col_off}_{row_off}.tif"
            out_img_path = os.path.join(DATA_DIR, OUTPUT_DIR, split_name, "images", out_img_name)
            with rasterio.open(out_img_path, "w", **img_profile) as dst_img:
                dst_img.write(tile["img_data"])

            out_msk_name = f"{tile['base_name']}_tile_{col_off}_{row_off}.png"
            out_msk_path = os.path.join(DATA_DIR, OUTPUT_DIR, split_name, "masks", out_msk_name)
            msk_png = (tile["mask_data"] * 255).astype(np.uint8)
            Image.fromarray(msk_png, mode="L").save(out_msk_path)

        total_pixels = white_pixels + black_pixels
        stats["splits"][split_name] = {
            "tiles": len(tile_list),
            "positive_tiles": pos_tiles,
            "negative_tiles": neg_tiles,
            "white_pixels": white_pixels,
            "black_pixels": black_pixels,
            "white_pixel_ratio": round(white_pixels / max(total_pixels, 1), 6),
            "pos_weight_bce": round(black_pixels / max(white_pixels, 1), 4),
        }
        print(
            f"  {split_name}: {pos_tiles} pos / {neg_tiles} neg tiles | "
            f"white pixel ratio {100 * stats['splits'][split_name]['white_pixel_ratio']:.4f}% | "
            f"BCE pos_weight={stats['splits'][split_name]['pos_weight_bce']:.2f}"
        )

    stats_path = os.path.join(DATA_DIR, OUTPUT_DIR, "dataset_stats.json")
    with open(stats_path, "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(f"\nDataset stats saved to {stats_path}")
    print("Preprocessing complete.")


if __name__ == "__main__":
    process_and_chip()
