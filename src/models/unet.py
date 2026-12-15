"""U-Net segmentation architecture for colorectal polyp segmentation."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class DoubleConv(nn.Module):
    """Two consecutive 3x3 Conv -> BatchNorm -> ReLU blocks with optional spatial dropout."""

    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = 0.0) -> None:
        super().__init__()
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        ]
        if dropout_rate > 0.0:
            layers.append(nn.Dropout2d(p=dropout_rate))
        layers.extend(
            [
                nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
                nn.BatchNorm2d(out_channels),
                nn.ReLU(inplace=True),
            ]
        )
        self.double_conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.double_conv(x)


class Down(nn.Module):
    """Downscaling with MaxPool2d followed by DoubleConv."""

    def __init__(self, in_channels: int, out_channels: int, dropout_rate: float = 0.0) -> None:
        super().__init__()
        self.maxpool_conv = nn.Sequential(
            nn.MaxPool2d(kernel_size=2, stride=2),
            DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.maxpool_conv(x)


class Up(nn.Module):
    """Upscaling (bilinear or transposed conv), skip connection concat, and DoubleConv."""

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        bilinear: bool = True,
        dropout_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if bilinear:
            self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
            self.conv = DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate)
        else:
            self.up = nn.ConvTranspose2d(in_channels // 2, in_channels // 2, kernel_size=2, stride=2)
            self.conv = DoubleConv(in_channels, out_channels, dropout_rate=dropout_rate)

    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        x1 = self.up(x1)
        diff_y = x2.size(2) - x1.size(2)
        diff_x = x2.size(3) - x1.size(3)
        if diff_y != 0 or diff_x != 0:
            x1 = F.pad(
                x1,
                [diff_x // 2, diff_x - diff_x // 2, diff_y // 2, diff_y - diff_y // 2],
            )
        x = torch.cat([x2, x1], dim=1)
        return self.conv(x)


class UNet(nn.Module):
    """Standard 4-stage encoder-decoder U-Net with skip connections.

    Outputs single-channel raw logits of shape (B, 1, H, W).
    """

    def __init__(
        self,
        in_channels: int = 3,
        out_channels: int = 1,
        base_channels: int = 32,
        bilinear: bool = True,
        dropout_rate: float = 0.15,
    ) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.base_channels = base_channels
        self.bilinear = bilinear
        self.dropout_rate = dropout_rate

        c1 = base_channels
        c2 = base_channels * 2
        c3 = base_channels * 4
        c4 = base_channels * 8
        factor = 2 if bilinear else 1
        c5 = (base_channels * 16) // factor

        self.inc = DoubleConv(in_channels, c1, dropout_rate=0.0)
        self.down1 = Down(c1, c2, dropout_rate=dropout_rate * 0.5)
        self.down2 = Down(c2, c3, dropout_rate=dropout_rate * 0.5)
        self.down3 = Down(c3, c4, dropout_rate=dropout_rate)
        self.down4 = Down(c4, c5, dropout_rate=dropout_rate)

        self.up1 = Up(c4 + c5, c4 // factor, bilinear=bilinear, dropout_rate=dropout_rate)
        self.up2 = Up(c3 + (c4 // factor), c3 // factor, bilinear=bilinear, dropout_rate=dropout_rate * 0.5)
        self.up3 = Up(c2 + (c3 // factor), c2 // factor, bilinear=bilinear, dropout_rate=dropout_rate * 0.5)
        self.up4 = Up(c1 + (c2 // factor), c1, bilinear=bilinear, dropout_rate=0.0)
        self.outc = nn.Conv2d(c1, out_channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1 = self.inc(x)
        x2 = self.down1(x1)
        x3 = self.down2(x2)
        x4 = self.down3(x3)
        x5 = self.down4(x4)

        x = self.up1(x5, x4)
        x = self.up2(x, x3)
        x = self.up3(x, x2)
        x = self.up4(x, x1)
        return self.outc(x)

    @torch.no_grad()
    def predict_proba(self, x: torch.Tensor) -> torch.Tensor:
        """Return sigmoid probability map in [0, 1] of shape (B, 1, H, W)."""
        return torch.sigmoid(self.forward(x))

    def enable_mc_dropout(self) -> None:
        """Enable dropout layers during inference while keeping BatchNorm frozen."""
        for module in self.modules():
            if isinstance(module, (nn.Dropout, nn.Dropout2d)):
                module.train()

    def count_parameters(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)
