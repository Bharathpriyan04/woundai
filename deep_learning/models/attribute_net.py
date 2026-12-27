"""
Model 2: Multi-Task Wound Characteristic Analyzer & Embedding Extractor.

Supports two backbones:
  - 'compact_cnn' (default): Lightweight residual-conv backbone ideal for CPU
    training & low-latency Render deployment without requiring external weight download.
  - 'efficientnet_b0': Torchvision EfficientNet-B0 backbone for GPU/Colab training.

Returns:
  - Per-attribute logits dictionary
  - L2-normalized embedding vector used for Out-of-Distribution (OOD) detection
    and Siamese longitudinal feature similarity.
"""

from __future__ import annotations

from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


DEFAULT_TASK_CLASSES: Dict[str, List[str]] = {
    "location": ["abdomen", "ankle", "patella", "cervical", "other"],
    "closure_method": ["sutures", "staples", "adhesives", "invisible"],
    "erythema": ["non_existent", "existent"],
    "exudate": ["non_existent", "serous", "purulent"],
    "edema": ["non_existent", "existent"],
    "appearance": ["incision_closed", "granulating_surface", "elevated_erythema"],
}


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_ch),
        )
        self.skip = (
            nn.Identity()
            if (stride == 1 and in_ch == out_ch)
            else nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        )
        self.act = nn.SiLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(self.conv(x) + self.skip(x))


class MultiTaskWoundNet(nn.Module):
    def __init__(
        self,
        task_classes: Dict[str, List[str]] | None = None,
        backbone: str = "compact_cnn",
        embedding_dim: int = 128,
        pretrained: bool = False,
    ) -> None:
        super().__init__()
        self.task_classes = task_classes or DEFAULT_TASK_CLASSES
        self.backbone_name = backbone

        if backbone == "efficientnet_b0":
            from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights

            weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
            eff = efficientnet_b0(weights=weights)
            self.features = eff.features
            feat_dim = 1280
            self.target_layer = self.features[-1]
        else:
            self.features = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=3, stride=2, padding=1, bias=False),
                nn.BatchNorm2d(32),
                nn.SiLU(inplace=True),
                _ConvBlock(32, 48, stride=2),
                _ConvBlock(48, 80, stride=2),
                _ConvBlock(80, 128, stride=2),
                _ConvBlock(128, 192, stride=2),
            )
            feat_dim = 192
            self.target_layer = self.features[-1]

        self.pool = nn.AdaptiveAvgPool2d(1)
        self.projector = nn.Sequential(
            nn.Linear(feat_dim, embedding_dim),
            nn.LayerNorm(embedding_dim),
            nn.SiLU(inplace=True),
        )
        self.dropout = nn.Dropout(0.25)
        self.heads = nn.ModuleDict(
            {name: nn.Linear(embedding_dim, len(classes)) for name, classes in self.task_classes.items()}
        )

    def forward(self, x: torch.Tensor) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:
        feat_map = self.features(x)
        pooled = self.pool(feat_map).flatten(1)
        emb = self.projector(pooled)
        dropped = self.dropout(emb)
        logits = {name: head(dropped) for name, head in self.heads.items()}
        return logits, F.normalize(emb, p=2, dim=1)
