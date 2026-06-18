"""Combined loss: Weighted BCE (early stability) + Focal Tversky (IoU focus)."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class WeightedBCELoss(nn.Module):
    """Binary cross-entropy with per-positive pixel weighting for class imbalance."""

    def __init__(self, pos_weight: float = 10.0):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor([pos_weight], dtype=torch.float32))

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return F.binary_cross_entropy_with_logits(
            logits,
            targets,
            pos_weight=self.pos_weight,
        )


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky loss — emphasizes recall on rare solar-panel pixels (alpha > beta).
    gamma < 1 sharpens focus on hard examples.
    """

    def __init__(self, alpha: float = 0.7, beta: float = 0.3, gamma: float = 0.75, smooth: float = 1e-6):
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        dims = (0, 2, 3)

        tp = (probs * targets).sum(dim=dims)
        fp = (probs * (1.0 - targets)).sum(dim=dims)
        fn = ((1.0 - probs) * targets).sum(dim=dims)

        tversky = (tp + self.smooth) / (tp + self.alpha * fn + self.beta * fp + self.smooth)
        focal_tversky = (1.0 - tversky) ** self.gamma
        return focal_tversky.mean()


class CombinedSolarLoss(nn.Module):
    """
    Weighted BCE for early-training stability + Focal Tversky for IoU optimization.
    BCE weight decays linearly from bce_start to bce_end over warmup_epochs.
    """

    def __init__(
        self,
        pos_weight: float = 10.0,
        bce_start: float = 0.55,
        bce_end: float = 0.15,
        warmup_epochs: int = 25,
        focal_alpha: float = 0.7,
        focal_beta: float = 0.3,
        focal_gamma: float = 0.75,
    ):
        super().__init__()
        self.bce_start = bce_start
        self.bce_end = bce_end
        self.warmup_epochs = warmup_epochs
        self.bce_loss = WeightedBCELoss(pos_weight=pos_weight)
        self.focal_tversky = FocalTverskyLoss(
            alpha=focal_alpha,
            beta=focal_beta,
            gamma=focal_gamma,
        )
        self.current_epoch = 1

    def set_epoch(self, epoch: int) -> None:
        self.current_epoch = epoch

    def bce_weight(self) -> float:
        if self.warmup_epochs <= 1:
            return self.bce_end
        t = min(1.0, (self.current_epoch - 1) / (self.warmup_epochs - 1))
        return self.bce_start + t * (self.bce_end - self.bce_start)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        w_bce = self.bce_weight()
        w_ft = 1.0 - w_bce
        return w_bce * self.bce_loss(logits, targets) + w_ft * self.focal_tversky(logits, targets)
