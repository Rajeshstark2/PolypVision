"""Pixel-Wise Modulated Dice Loss (PM Dice Loss) and loss factory.

Reference paper:
    Seyed Mohsen Hosseini, "Pixel-wise Modulated Dice Loss for Medical Image Segmentation",
    IEEE Access, 2026 (DOI: 10.1109/ACCESS.2026.3683817; preprint arXiv:2506.15744).

Mathematical formulation (Eq. 5 of Hosseini, 2026):
    For C classes (for binary segmentation, C = 2: foreground c=1 and background c=0):

        m_{c,i} = |y_{c,i} - stop_gradient(p_{c,i})|^{gamma_c}

        L_PM-Dice = 1 - (1 / C) * sum_{c=1}^{C} [
            (2 * sum_i (m_{c,i} * y_{c,i} * p_{c,i}) + eps)
            / (sum_i (m_{c,i} * (y_{c,i}^2 + p_{c,i}^2)) + eps)
        ]

    Crucial property from the paper (Section 2):
    No gradient flows through the modulating term m_{c,i} (p_{c,i} is detached via
    `.detach()`), treating m_{c,i} as a dynamic 2D pixel-wise hyperparameter so that
    minimizing the loss preserves Dice optimization behavior while amplifying gradient
    emphasis on difficult / boundary pixels. When gamma_fg = gamma_bg = 0, PM Dice
    reduces identically to the squared-denominator Dice loss (Eq. 4).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from src.losses.dice_loss import BCEDiceLoss, BCELossWrapper, DiceLoss


class PMDiceLoss(nn.Module):
    """Pixel-Wise Modulated Dice Loss operating on raw logits."""

    def __init__(
        self,
        gamma_fg: float = 1.0,
        gamma_bg: float = 1.0,
        eps: float = 1e-4,
        include_background: bool = True,
    ) -> None:
        super().__init__()
        if gamma_fg < 0 or gamma_bg < 0:
            raise ValueError("Focusing parameters gamma_fg and gamma_bg must be non-negative.")
        self.gamma_fg = float(gamma_fg)
        self.gamma_bg = float(gamma_bg)
        self.eps = float(eps)
        self.include_background = bool(include_background)

    def _modulated_class_dice(
        self, probs: torch.Tensor, targets: torch.Tensor, gamma: float
    ) -> torch.Tensor:
        b = probs.shape[0]
        p = probs.reshape(b, -1)
        y = targets.reshape(b, -1)

        # Detach prediction when computing modulating factor m_i (no gradient update through m_i)
        with torch.no_grad():
            if gamma == 0.0:
                m = torch.ones_like(p)
            else:
                m = torch.abs(y - p.detach()).pow(gamma)

        numerator = 2.0 * torch.sum(m * y * p, dim=1) + self.eps
        denominator = torch.sum(m * (y * y + p * p), dim=1) + self.eps
        pm_dice = numerator / denominator
        return 1.0 - pm_dice.mean()

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs_fg = torch.sigmoid(logits)
        targets_fg = targets.float()

        loss_fg = self._modulated_class_dice(probs_fg, targets_fg, self.gamma_fg)
        if not self.include_background:
            return loss_fg

        probs_bg = 1.0 - probs_fg
        targets_bg = 1.0 - targets_fg
        loss_bg = self._modulated_class_dice(probs_bg, targets_bg, self.gamma_bg)
        return 0.5 * (loss_fg + loss_bg)


class BCEPMDiceLoss(nn.Module):
    """Compound BCE + Pixel-Wise Modulated Dice Loss."""

    def __init__(
        self,
        bce_weight: float = 0.5,
        pm_dice_weight: float = 0.5,
        gamma_fg: float = 1.0,
        gamma_bg: float = 1.0,
        eps: float = 1e-4,
    ) -> None:
        super().__init__()
        self.bce_weight = float(bce_weight)
        self.pm_dice_weight = float(pm_dice_weight)
        self.bce = nn.BCEWithLogitsLoss()
        self.pm_dice = PMDiceLoss(gamma_fg=gamma_fg, gamma_bg=gamma_bg, eps=eps)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        targets_f = targets.float()
        return self.bce_weight * self.bce(logits, targets_f) + self.pm_dice_weight * self.pm_dice(
            logits, targets_f
        )


LOSS_DISPLAY_NAMES = {
    "bce": "Binary Cross Entropy (BCE)",
    "dice": "Dice Loss",
    "bce_dice": "Combined BCE + Dice Loss",
    "pm_dice": "Pixel-Wise Modulated Dice Loss (PM Dice)",
    "bce_pm_dice": "Combined BCE + PM Dice Loss",
}


def get_loss_function(
    name: str,
    gamma_fg: float = 1.0,
    gamma_bg: float = 1.0,
    eps: float = 1e-4,
    bce_weight: float = 0.5,
    dice_weight: float = 0.5,
) -> nn.Module:
    """Instantiate a configured segmentation loss function by key."""
    key = name.strip().lower()
    if key == "bce":
        return BCELossWrapper()
    if key == "dice":
        return DiceLoss(eps=eps, include_background=True, squared_denominator=True)
    if key == "bce_dice":
        return BCEDiceLoss(bce_weight=bce_weight, dice_weight=dice_weight, eps=eps)
    if key == "pm_dice":
        return PMDiceLoss(gamma_fg=gamma_fg, gamma_bg=gamma_bg, eps=eps, include_background=True)
    if key == "bce_pm_dice":
        return BCEPMDiceLoss(
            bce_weight=bce_weight,
            pm_dice_weight=dice_weight,
            gamma_fg=gamma_fg,
            gamma_bg=gamma_bg,
            eps=eps,
        )
    raise ValueError(
        f"Unknown loss function {name!r}. Valid options: {list(LOSS_DISPLAY_NAMES.keys())}"
    )
