"""Standard Binary Cross Entropy, Dice, and Combined BCE + Dice loss functions."""

from __future__ import annotations

import torch
import torch.nn as nn


class BCELossWrapper(nn.Module):
    """Numerically stable Binary Cross Entropy loss operating on raw logits."""

    def __init__(self) -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets.float())


class DiceLoss(nn.Module):
    """Soft Dice loss for binary segmentation operating on raw logits.

    Supports both foreground-only Dice and two-class (foreground + background)
    squared-denominator Dice as defined in Eq. (4) of Hosseini (2026) so that
    Dice vs. PM Dice comparisons use an identical baseline formulation.
    """

    def __init__(
        self,
        eps: float = 1e-4,
        include_background: bool = True,
        squared_denominator: bool = True,
    ) -> None:
        super().__init__()
        self.eps = float(eps)
        self.include_background = bool(include_background)
        self.squared_denominator = bool(squared_denominator)

    def _class_dice_loss(self, probs: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Flatten spatial dimensions per sample: (B, N)
        b = probs.shape[0]
        p = probs.reshape(b, -1)
        y = targets.reshape(b, -1)

        intersection = torch.sum(y * p, dim=1)
        if self.squared_denominator:
            denom = torch.sum(y * y + p * p, dim=1)
        else:
            denom = torch.sum(y + p, dim=1)

        dice = (2.0 * intersection + self.eps) / (denom + self.eps)
        return 1.0 - dice.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs_fg = torch.sigmoid(logits)
        targets_fg = targets.float()

        loss_fg = self._class_dice_loss(probs_fg, targets_fg)
        if not self.include_background:
            return loss_fg

        probs_bg = 1.0 - probs_fg
        targets_bg = 1.0 - targets_fg
        loss_bg = self._class_dice_loss(probs_bg, targets_bg)
        return 0.5 * (loss_fg + loss_bg)


class BCEDiceLoss(nn.Module):
    """Weighted combination of Binary Cross Entropy and Soft Dice loss."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        dice_weight: float = 0.5,
        eps: float = 1e-4,
        include_background: bool = True,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.dice_weight = float(dice_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.dice = DiceLoss(eps=eps, include_background=include_background)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        return self.bce_weight * self.bce(logits, targets_f) + self.dice_weight * self.dice(
            logits, targets_f
        )
