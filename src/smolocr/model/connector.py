"""2x2 patch merge + 2-layer MLP connector, as in PaddleOCR-VL.

SigLIP2-So400m gives 32x32 patches of width 1152 per 512 px tile. Merging each 2x2 block
gives 16x16 = 256 tokens of width 4608, projected to the LLM width (2048 for SmolLM2-1.7B,
960 for the 360M ablation).
"""

from __future__ import annotations

import torch
from torch import nn


class MergeMLPConnector(nn.Module):
    def __init__(self, vision_hidden: int = 1152, lm_hidden: int = 2048, merge: int = 2):
        super().__init__()
        self.norm = nn.LayerNorm(vision_hidden, eps=1e-5)
        self.merge = merge
        self.proj = nn.Sequential(
            nn.Linear(vision_hidden * merge * merge, lm_hidden),
            nn.GELU(),
            nn.Linear(lm_hidden, lm_hidden),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(batch, n_patches, vision_hidden), square grid -> (batch, n_patches / m^2, lm_hidden)."""
        b, n, d = x.shape
        side = int(n**0.5)
        m = self.merge
        if not side or side * side != n or side % m:
            raise ValueError("invalid patch grid")
        x = self.norm(x)
        x = x.view(b, side // m, m, side // m, m, d).permute(0, 1, 3, 2, 4, 5)
        x = x.reshape(b, (side // m) ** 2, m * m * d)
        return self.proj(x)


def freeze_for_stage1(model: nn.Module, connector_attr: str = "MP") -> None:
    """Stage 1: train only the connector. nanoVLM names the modality projector `MP` (to verify)."""
    for p in model.parameters():
        p.requires_grad = False
    for p in getattr(model, connector_attr).parameters():
        p.requires_grad = True
