"""SegFormer (MiT-B3 / MiT-B5) with hierarchical Vision Transformer encoder."""

import torch
import torch.nn as nn
from transformers import SegformerForSemanticSegmentation

SEGFORMER_MODEL_IDS = {
    "mit-b3": "nvidia/segformer-b3-finetuned-ade-512-512",
    "mit-b5": "nvidia/segformer-b5-finetuned-ade-512-512",
}

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class SolarSegFormer(nn.Module):
    """
    SegFormer binary segmentation head on top of MiT (Mix Transformer / ViT-style) encoder.
    Outputs a single-channel logit map at input resolution.
    """

    def __init__(self, backbone: str = "mit-b3", pretrained: bool = True):
        super().__init__()
        if backbone not in SEGFORMER_MODEL_IDS:
            raise ValueError(f"Unknown backbone '{backbone}'. Choose from {list(SEGFORMER_MODEL_IDS)}")

        model_id = SEGFORMER_MODEL_IDS[backbone]
        if pretrained:
            self.segformer = SegformerForSemanticSegmentation.from_pretrained(
                model_id,
                num_labels=2,
                ignore_mismatched_sizes=True,
            )
        else:
            from transformers import SegformerConfig

            config = SegformerConfig.from_pretrained(model_id)
            config.num_labels = 2
            self.segformer = SegformerForSemanticSegmentation(config)

        mean = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)
        std = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
        self.register_buffer("norm_mean", mean)
        self.register_buffer("norm_std", std)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.norm_mean) / self.norm_std

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pixel_values = self.normalize(x)
        outputs = self.segformer(pixel_values=pixel_values)
        logits = outputs.logits
        if logits.shape[-2:] != x.shape[-2:]:
            logits = nn.functional.interpolate(
                logits,
                size=x.shape[-2:],
                mode="bilinear",
                align_corners=False,
            )
        return logits[:, 1:2, :, :]

    @staticmethod
    def recommended_batch_size(backbone: str) -> int:
        return 2 if backbone == "mit-b5" else 4
