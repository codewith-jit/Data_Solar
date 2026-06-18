import argparse
import glob
import json
import os
import random
import time
from datetime import timedelta

import numpy as np
import rasterio
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler
from tqdm import tqdm

from losses import CombinedSolarLoss
from model import SolarSegFormer
from thresholding import otsu_threshold_tensor

# =====================================================================
# HYPERPARAMETERS
# =====================================================================
BACKBONE = "mit-b3"
EPOCHS = 80
LEARNING_RATE = 6e-5
WEIGHT_DECAY = 1e-4
USE_BANDS = [1, 2, 3]
DATA_DIR = "dataset"
CHECKPOINT_PATH = "best_segformer.pth"
LAST_CHECKPOINT_PATH = "last_segformer.pth"
SEED = 42
NEG_TO_POS_RATIO = 1.5
POSITIVE_SAMPLE_RATIO = 0.42
NUM_WORKERS = 0
EARLY_STOP_PATIENCE = 15
FINETUNE_EPOCHS = 15
FINETUNE_LR = 1e-5
HARD_NEG_FRACTION = 0.7
# =====================================================================


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class TrainingTimer:
    def __init__(self):
        self.start = time.time()
        self.epoch_start = self.start

    def elapsed(self) -> str:
        return str(timedelta(seconds=int(time.time() - self.start)))

    def start_epoch(self) -> None:
        self.epoch_start = time.time()

    def epoch_elapsed(self) -> str:
        return str(timedelta(seconds=int(time.time() - self.epoch_start)))


def require_cuda() -> torch.device:
    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU is required for training. No GPU detected. "
            "Install PyTorch with CUDA support and ensure the RTX GPU is available."
        )
    device = torch.device("cuda:0")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("high")

    capability = torch.cuda.get_device_capability(0)
    if capability[0] >= 12:
        print(
            "Note: RTX 50-series (Blackwell sm_120) requires PyTorch cu128+ wheels. "
            "If training fails, run: pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128"
        )
    return device


def get_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type == "cuda" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class SolarDataset(Dataset):
    def __init__(
        self,
        data_root: str,
        split: str = "train",
        use_bands=None,
        augment: bool = False,
        neg_to_pos_ratio: float | None = None,
    ):
        if use_bands is None:
            use_bands = [1, 2, 3]
        self.split = split
        self.use_bands = use_bands
        self.augment = augment
        self.neg_to_pos_ratio = neg_to_pos_ratio

        images_dir = os.path.join(data_root, split, "images")
        masks_dir = os.path.join(data_root, split, "masks")
        self.all_image_paths = sorted(glob.glob(os.path.join(images_dir, "*.tif")))
        self.all_mask_paths = sorted(glob.glob(os.path.join(masks_dir, "*.png")))

        if len(self.all_image_paths) == 0:
            raise FileNotFoundError(f"No images found in {images_dir}. Run preprocess.py first.")
        assert len(self.all_image_paths) == len(self.all_mask_paths), (
            f"Mismatch in {split}: {len(self.all_image_paths)} images vs {len(self.all_mask_paths)} masks"
        )

        self.all_is_positive = []
        self.all_positive_pixels = []
        for msk_path in self.all_mask_paths:
            with Image.open(msk_path) as msk_img:
                arr = np.array(msk_img)
            pos_pixels = int((arr > 127).sum())
            self.all_positive_pixels.append(pos_pixels)
            self.all_is_positive.append(pos_pixels > 0)

        self.pos_indices = [i for i, is_pos in enumerate(self.all_is_positive) if is_pos]
        self.neg_indices = [i for i, is_pos in enumerate(self.all_is_positive) if not is_pos]
        self.resample_negatives()

    def resample_negatives(self, hard_scores: dict[int, float] | None = None) -> None:
        if self.split == "train" and self.neg_to_pos_ratio is not None and self.pos_indices:
            num_neg = int(len(self.pos_indices) * self.neg_to_pos_ratio)
            num_neg = min(num_neg, len(self.neg_indices))

            if hard_scores and num_neg > 0:
                ranked = sorted(self.neg_indices, key=lambda i: hard_scores.get(i, 0.0), reverse=True)
                num_hard = max(1, int(num_neg * HARD_NEG_FRACTION))
                hard_picks = ranked[:num_hard]
                remaining = [i for i in self.neg_indices if i not in hard_picks]
                num_random = num_neg - len(hard_picks)
                random_neg = random.sample(remaining, min(num_random, len(remaining))) if num_random > 0 else []
                selected_neg = hard_picks + random_neg
            elif num_neg > 0:
                selected_neg = random.sample(self.neg_indices, num_neg)
            else:
                selected_neg = []
            self.selected_indices = sorted(self.pos_indices + selected_neg)
        else:
            self.selected_indices = list(range(len(self.all_image_paths)))

        self.image_paths = [self.all_image_paths[i] for i in self.selected_indices]
        self.mask_paths = [self.all_mask_paths[i] for i in self.selected_indices]
        self.is_positive = [self.all_is_positive[i] for i in self.selected_indices]

        pos_count = sum(self.is_positive)
        print(
            f"Loaded {self.split}: {len(self.image_paths)} tiles "
            f"({pos_count} positive, {len(self.image_paths) - pos_count} negative)"
        )

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int):
        with rasterio.open(self.image_paths[idx]) as src:
            img = src.read(self.use_bands).astype(np.float32)
        img = np.clip(img / 2047.0, 0.0, 1.0)

        msk = np.array(Image.open(self.mask_paths[idx])).astype(np.float32)
        msk = (msk > 127).astype(np.float32)
        msk = np.expand_dims(msk, axis=0)

        img_tensor = torch.from_numpy(img)
        msk_tensor = torch.from_numpy(msk)

        if self.augment:
            if random.random() > 0.5:
                img_tensor = torch.flip(img_tensor, dims=[2])
                msk_tensor = torch.flip(msk_tensor, dims=[2])
            if random.random() > 0.5:
                img_tensor = torch.flip(img_tensor, dims=[1])
                msk_tensor = torch.flip(msk_tensor, dims=[1])
            if random.random() > 0.5:
                k = random.randint(1, 3)
                img_tensor = torch.rot90(img_tensor, k, dims=[1, 2])
                msk_tensor = torch.rot90(msk_tensor, k, dims=[1, 2])

        return img_tensor, msk_tensor


@torch.no_grad()
def calculate_metrics(logits: torch.Tensor, targets: torch.Tensor, threshold: float | None = None):
    probs = torch.sigmoid(logits)
    if threshold is None:
        threshold = otsu_threshold_tensor(probs)
    preds = (probs > threshold).float()

    tp = (preds * targets).sum().item()
    fp = (preds * (1.0 - targets)).sum().item()
    fn = ((1.0 - preds) * targets).sum().item()

    precision = (tp + 1e-6) / (tp + fp + 1e-6)
    recall = (tp + 1e-6) / (tp + fn + 1e-6)
    iou = (tp + 1e-6) / (tp + fp + fn + 1e-6)
    f1 = (2.0 * tp + 1e-6) / (2.0 * tp + fp + fn + 1e-6)
    return iou, f1, precision, recall, threshold


def train_one_epoch(model, loader, optimizer, criterion, scaler, device, amp_dtype, timer):
    model.train()
    running_loss = 0.0
    running_iou = 0.0
    running_f1 = 0.0
    sample_count = 0

    progress = tqdm(loader, desc="Training", leave=False)
    for images, masks in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            outputs = model(images)
            loss = criterion(outputs, masks)

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        scaler.step(optimizer)
        scaler.update()

        batch_size = images.size(0)
        sample_count += batch_size
        running_loss += loss.item() * batch_size
        iou, f1, _, _, _ = calculate_metrics(outputs, masks)
        running_iou += iou * batch_size
        running_f1 += f1 * batch_size

        progress.set_postfix(
            loss=f"{running_loss / sample_count:.4f}",
            mean_iou=f"{running_iou / sample_count:.4f}",
            f1_score=f"{running_f1 / sample_count:.4f}",
            elapsed=timer.elapsed(),
        )

    n = len(loader.dataset)
    return running_loss / n, running_iou / n, running_f1 / n


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp_dtype, timer, desc="Validation"):
    model.eval()
    running_loss = 0.0
    running_iou = 0.0
    running_f1 = 0.0
    sample_count = 0
    thresholds = []

    progress = tqdm(loader, desc=desc, leave=False)
    for images, masks in progress:
        images = images.to(device, non_blocking=True)
        masks = masks.to(device, non_blocking=True)

        with torch.amp.autocast("cuda", dtype=amp_dtype):
            outputs = model(images)
            loss = criterion(outputs, masks)

        batch_size = images.size(0)
        sample_count += batch_size
        running_loss += loss.item() * batch_size
        iou, f1, _, _, thresh = calculate_metrics(outputs, masks)
        thresholds.append(thresh)
        running_iou += iou * batch_size
        running_f1 += f1 * batch_size

        progress.set_postfix(
            loss=f"{running_loss / sample_count:.4f}",
            mean_iou=f"{running_iou / sample_count:.4f}",
            f1_score=f"{running_f1 / sample_count:.4f}",
            otsu=f"{np.mean(thresholds):.3f}",
            elapsed=timer.elapsed(),
        )

    n = len(loader.dataset)
    return running_loss / n, running_iou / n, running_f1 / n, float(np.mean(thresholds))


@torch.no_grad()
def compute_hard_negative_scores(model, dataset: SolarDataset, device, amp_dtype, batch_size: int = 8):
    """Score negative tiles by mean predicted panel probability (higher = harder false-positive)."""
    model.eval()
    scores: dict[int, float] = {}
    if not dataset.neg_indices:
        return scores

    loader = DataLoader(
        _HardNegativeSubset(dataset, dataset.neg_indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    idx_iter = iter(dataset.neg_indices)
    for images, _ in loader:
        images = images.to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            outputs = model(images)
            probs = torch.sigmoid(outputs).squeeze(1)
        for prob_map in probs:
            idx = next(idx_iter)
            scores[idx] = float(prob_map.mean().item())
    return scores


class _HardNegativeSubset(Dataset):
    """Run hard-negative scoring on the full negative tile pool."""

    def __init__(self, base: SolarDataset, indices: list[int]):
        self.base = base
        self.indices = indices

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int):
        global_idx = self.indices[idx]
        with rasterio.open(self.base.all_image_paths[global_idx]) as src:
            img = src.read(self.base.use_bands).astype(np.float32)
        img = np.clip(img / 2047.0, 0.0, 1.0)
        return torch.from_numpy(img), torch.zeros(1, img.shape[1], img.shape[2])


def load_pos_weight(data_dir: str) -> float:
    stats_path = os.path.join(data_dir, "dataset_stats.json")
    if os.path.exists(stats_path):
        with open(stats_path, encoding="utf-8") as f:
            stats = json.load(f)
        return float(stats["splits"]["train"]["pos_weight_bce"])
    return 15.0


def save_training_checkpoint(
    path: str,
    epoch: int,
    backbone: str,
    model,
    optimizer,
    scheduler,
    scaler,
    best_val_iou: float,
    patience_counter: int,
    val_iou: float,
    val_f1: float,
    val_loss: float,
    val_otsu: float,
    is_best: bool = False,
) -> None:
    payload = {
        "epoch": epoch,
        "backbone": backbone,
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict() if scaler.is_enabled() else None,
        "best_val_iou": best_val_iou,
        "patience_counter": patience_counter,
        "val_iou": val_iou,
        "val_f1": val_f1,
        "val_loss": val_loss,
        "otsu_threshold": val_otsu,
        "is_best": is_best,
    }
    torch.save(payload, path)


def load_training_checkpoint(path: str, device: torch.device):
    if not os.path.exists(path):
        raise FileNotFoundError(f"Checkpoint not found: {path}")
    checkpoint = torch.load(path, map_location=device, weights_only=False)
    return checkpoint


def build_train_loader(train_dataset, batch_size, device):
    pos_count = sum(train_dataset.is_positive)
    neg_count = len(train_dataset) - pos_count

    if pos_count > 0 and neg_count > 0:
        pos_weight = POSITIVE_SAMPLE_RATIO / pos_count
        neg_weight = (1.0 - POSITIVE_SAMPLE_RATIO) / neg_count
        sample_weights = [pos_weight if is_pos else neg_weight for is_pos in train_dataset.is_positive]
        sampler = WeightedRandomSampler(
            weights=sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
        )
        print(f"WeightedRandomSampler enabled (target positive tile ratio = {POSITIVE_SAMPLE_RATIO:.0%})")
        return DataLoader(
            train_dataset,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=True,
            drop_last=True,
        )

    return DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=NUM_WORKERS,
        pin_memory=True,
        drop_last=True,
    )


def main():
    parser = argparse.ArgumentParser(description="Train SegFormer for solar panel segmentation")
    parser.add_argument("--backbone", type=str, default=BACKBONE, choices=["mit-b3", "mit-b5"])
    parser.add_argument("--epochs", type=int, default=EPOCHS)
    parser.add_argument("--data-dir", type=str, default=DATA_DIR)
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Resume from checkpoint (.pth). Defaults to last_segformer.pth if present.",
    )
    parser.add_argument(
        "--no-early-stop",
        action="store_true",
        help="Train for the full epoch budget without early stopping.",
    )
    parser.add_argument(
        "--finetune",
        action="store_true",
        help=f"Short fine-tune: lr={FINETUNE_LR}, {FINETUNE_EPOCHS} epochs, hard-negative mining.",
    )
    parser.add_argument("--lr", type=float, default=None, help="Override learning rate")
    parser.add_argument(
        "--hard-negative-mining",
        action="store_true",
        help="Oversample negative tiles where the model predicts panels (blue roofs, green fields).",
    )
    args = parser.parse_args()

    if args.finetune:
        args.hard_negative_mining = True
        if args.lr is None:
            args.lr = FINETUNE_LR
        if args.epochs == EPOCHS:
            args.epochs = FINETUNE_EPOCHS
        if not args.no_early_stop:
            args.no_early_stop = True
        if args.resume is None and os.path.exists(CHECKPOINT_PATH):
            args.resume = CHECKPOINT_PATH
            print(f"Fine-tune mode: loading '{CHECKPOINT_PATH}'")

    set_seed(SEED)
    device = require_cuda()
    amp_dtype = get_amp_dtype(device)
    batch_size = SolarSegFormer.recommended_batch_size(args.backbone)
    timer = TrainingTimer()

    print("=" * 72)
    print("Solar Panel Segmentation — SegFormer (MiT / ViT encoder)")
    print("=" * 72)
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / (1024 ** 3):.2f} GB")
    print(f"Backbone: {args.backbone} | Batch size: {batch_size} | Epochs: {args.epochs}")
    print(f"AMP dtype: {amp_dtype} | Loss: Weighted BCE + Focal Tversky")
    print(f"Thresholding: Otsu (dynamic) | Timer started: {timer.elapsed()}")
    print("=" * 72)

    if not os.path.exists(os.path.join(args.data_dir, "train")):
        raise FileNotFoundError(f"Dataset not found at '{args.data_dir}'. Run preprocess.py first.")

    pos_weight = load_pos_weight(args.data_dir)
    print(f"Pixel-level BCE pos_weight from dataset stats: {pos_weight:.2f}")

    train_dataset = SolarDataset(
        args.data_dir,
        split="train",
        use_bands=USE_BANDS,
        augment=True,
        neg_to_pos_ratio=NEG_TO_POS_RATIO,
    )
    val_dataset = SolarDataset(args.data_dir, split="val", use_bands=USE_BANDS, augment=False)
    test_dataset = SolarDataset(args.data_dir, split="test", use_bands=USE_BANDS, augment=False)

    train_loader = build_train_loader(train_dataset, batch_size, device)
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True,
    )

    resume_path = args.resume
    if resume_path is None and os.path.exists(LAST_CHECKPOINT_PATH):
        resume_path = LAST_CHECKPOINT_PATH
        print(f"Auto-resuming from '{LAST_CHECKPOINT_PATH}'")

    print(f"\nInitializing SegFormer ({args.backbone})...")
    if resume_path:
        ckpt = load_training_checkpoint(resume_path, device)
        backbone = ckpt.get("backbone", args.backbone)
        if backbone != args.backbone:
            print(f"Warning: checkpoint backbone is {backbone}; overriding --backbone={args.backbone}")
            backbone = args.backbone
        model = SolarSegFormer(backbone=backbone, pretrained=False).to(device)
        model.load_state_dict(ckpt["model_state_dict"])
        print(f"Resumed weights from '{resume_path}' (saved at epoch {ckpt['epoch']}, Val IoU={ckpt.get('val_iou', 0):.4f})")
    else:
        model = SolarSegFormer(backbone=args.backbone, pretrained=True).to(device)

    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {param_count:,}")

    criterion = CombinedSolarLoss(pos_weight=pos_weight).to(device)
    learning_rate = args.lr if args.lr is not None else LEARNING_RATE
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=WEIGHT_DECAY)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=10, T_mult=2, eta_min=1e-6)
    scaler = torch.amp.GradScaler("cuda", enabled=(amp_dtype == torch.float16))

    start_epoch = 1
    best_val_iou = 0.0
    patience_counter = 0

    if resume_path:
        ckpt = load_training_checkpoint(resume_path, device)
        if "optimizer_state_dict" in ckpt:
            optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        if ckpt.get("scheduler_state_dict"):
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        if ckpt.get("scaler_state_dict") and scaler.is_enabled():
            scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = int(ckpt["epoch"]) + 1
        best_val_iou = float(ckpt.get("best_val_iou", ckpt.get("val_iou", 0.0)))
        patience_counter = 0 if args.no_early_stop else int(ckpt.get("patience_counter", 0))
        print(
            f"Continuing from epoch {start_epoch}/{args.epochs} | "
            f"best Val IoU so far: {best_val_iou:.4f} | patience reset: {patience_counter == 0}"
        )

    if args.finetune and resume_path:
        args.epochs = start_epoch + FINETUNE_EPOCHS - 1
        for param_group in optimizer.param_groups:
            param_group["lr"] = learning_rate
        print(f"Fine-tune: running epochs {start_epoch}–{args.epochs} at lr={learning_rate:.1e}")

    if args.hard_negative_mining:
        print(f"Hard-negative mining enabled ({HARD_NEG_FRACTION:.0%} hardest negatives per resample)")

    if args.no_early_stop:
        print("Early stopping disabled — will run until the epoch budget is exhausted.")

    print("\nStarting training...\n")
    for epoch in range(start_epoch, args.epochs + 1):
        timer.start_epoch()
        criterion.set_epoch(epoch)

        if hasattr(train_dataset, "resample_negatives"):
            hard_scores = None
            if args.hard_negative_mining:
                hard_scores = compute_hard_negative_scores(
                    model, train_dataset, device, amp_dtype, batch_size=batch_size
                )
            train_dataset.resample_negatives(hard_scores=hard_scores)
            if args.hard_negative_mining and hard_scores:
                train_loader = build_train_loader(train_dataset, batch_size, device)

        train_loss, train_iou, train_f1 = train_one_epoch(
            model, train_loader, optimizer, criterion, scaler, device, amp_dtype, timer
        )
        val_loss, val_iou, val_f1, val_otsu = evaluate(
            model, val_loader, criterion, device, amp_dtype, timer, desc="Validation"
        )
        scheduler.step()

        bce_w = criterion.bce_weight()
        lr = optimizer.param_groups[0]["lr"]
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"[Train] loss={train_loss:.4f} IoU={train_iou:.4f} F1={train_f1:.4f} | "
            f"[Val] loss={val_loss:.4f} IoU={val_iou:.4f} F1={val_f1:.4f} otsu={val_otsu:.3f} | "
            f"BCE_w={bce_w:.2f} lr={lr:.2e} | epoch_time={timer.epoch_elapsed()} total={timer.elapsed()}"
        )

        is_best = val_iou > best_val_iou
        if is_best:
            best_val_iou = val_iou
            patience_counter = 0
            save_training_checkpoint(
                CHECKPOINT_PATH,
                epoch,
                args.backbone,
                model,
                optimizer,
                scheduler,
                scaler,
                best_val_iou,
                patience_counter,
                val_iou,
                val_f1,
                val_loss,
                val_otsu,
                is_best=True,
            )
            print(f"  => Saved best checkpoint '{CHECKPOINT_PATH}' (Val IoU={val_iou:.4f})")
        else:
            patience_counter += 1
            if not args.no_early_stop and patience_counter >= EARLY_STOP_PATIENCE:
                print(f"Early stopping after {EARLY_STOP_PATIENCE} epochs without improvement.")
                break

        save_training_checkpoint(
            LAST_CHECKPOINT_PATH,
            epoch,
            args.backbone,
            model,
            optimizer,
            scheduler,
            scaler,
            best_val_iou,
            patience_counter,
            val_iou,
            val_f1,
            val_loss,
            val_otsu,
            is_best=is_best,
        )

    if os.path.exists(CHECKPOINT_PATH):
        checkpoint = torch.load(CHECKPOINT_PATH, map_location=device, weights_only=False)
        model.load_state_dict(checkpoint["model_state_dict"])
        print(f"\nLoaded best checkpoint from epoch {checkpoint['epoch']} for test evaluation.")

    test_loss, test_iou, test_f1, test_otsu = evaluate(
        model, test_loader, criterion, device, amp_dtype, timer, desc="Test"
    )
    print("\n" + "=" * 72)
    print("FINAL RESULTS")
    print(f"  Best Val IoU : {best_val_iou:.4f}")
    print(f"  Test Loss    : {test_loss:.4f}")
    print(f"  Test IoU     : {test_iou:.4f}  (Otsu threshold ~ {test_otsu:.3f})")
    print(f"  Test F1      : {test_f1:.4f}")
    print(f"  Total time   : {timer.elapsed()}")
    print("=" * 72)


if __name__ == "__main__":
    main()
