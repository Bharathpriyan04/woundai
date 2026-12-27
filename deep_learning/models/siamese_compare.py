"""
Model 3: Siamese CNN for Longitudinal Wound Image Feature Comparison.

IMPORTANT CLINICAL NOTE:
  This module measures visual feature similarity and segmented pixel-area
  differences across two dated observations. It does NOT confirm clinical
  healing or predict an exact recovery date.
"""

from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn
import torch.nn.functional as F


class SiameseWoundComparator(nn.Module):
    """Shared lightweight encoder comparing two wound images in embedding space."""

    def __init__(self, embedding_dim: int = 64) -> None:
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Conv2d(3, 24, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(24),
            nn.ReLU(inplace=True),
            nn.Conv2d(24, 48, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 96, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(96),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(96, embedding_dim),
        )
        self.diff_head = nn.Sequential(
            nn.Linear(embedding_dim * 2, 32),
            nn.ReLU(inplace=True),
            nn.Linear(32, 1),
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.encoder(x), p=2, dim=1)

    def forward(self, img_a: torch.Tensor, img_b: torch.Tensor) -> Dict[str, torch.Tensor]:
        emb_a = self.encode(img_a)
        emb_b = self.encode(img_b)
        abs_diff = torch.abs(emb_a - emb_b)
        signed_diff = emb_b - emb_a
        cosine_sim = (emb_a * emb_b).sum(dim=1)
        change_logit = self.diff_head(torch.cat([abs_diff, signed_diff], dim=1)).squeeze(1)
        return {
            "embedding_a": emb_a,
            "embedding_b": emb_b,
            "cosine_similarity": cosine_sim,
            "change_probability": torch.sigmoid(change_logit),
            "change_logit": change_logit,
        }
