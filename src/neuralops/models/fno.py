from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from neuralops.models.spectral import SpectralConv1d, SpectralConv2d


def _is_smooth(n: int) -> bool:
    for p in (2, 3, 5):
        while n % p == 0:
            n //= p
    return n == 1


def _padding(size: int, fraction: float) -> int:
    if fraction <= 0:
        return 0
    target = math.ceil(size * (1.0 + fraction))
    while not _is_smooth(target):
        target += 1
    return target - size


class FNO1d(nn.Module):
    def __init__(
        self,
        modes: int = 16,
        width: int = 64,
        num_layers: int = 4,
        in_channels: int = 1,
        out_channels: int = 1,
        projection_width: int = 128,
        padding_fraction: float = 0.0,
    ) -> None:
        super().__init__()
        self.padding_fraction = padding_fraction
        self.lift = nn.Conv1d(in_channels + 1, width, 1)
        self.spectral = nn.ModuleList(
            SpectralConv1d(width, width, modes) for _ in range(num_layers)
        )
        self.pointwise = nn.ModuleList(nn.Conv1d(width, width, 1) for _ in range(num_layers))
        self.project = nn.Sequential(
            nn.Conv1d(width, projection_width, 1),
            nn.GELU(),
            nn.Conv1d(projection_width, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, n = x.shape
        grid = torch.linspace(0.0, 1.0, n, device=x.device, dtype=x.dtype)
        x = torch.cat([x, grid.expand(batch, 1, n)], dim=1)
        x = self.lift(x)
        pad = _padding(n, self.padding_fraction)
        if pad:
            x = F.pad(x, (0, pad))
        last = len(self.spectral) - 1
        for i, (spectral, pointwise) in enumerate(zip(self.spectral, self.pointwise, strict=True)):
            x = spectral(x) + pointwise(x)
            if i < last:
                x = F.gelu(x)
        if pad:
            x = x[..., :n]
        return self.project(x)


class FNO2d(nn.Module):
    def __init__(
        self,
        modes1: int = 12,
        modes2: int = 12,
        width: int = 32,
        num_layers: int = 4,
        in_channels: int = 1,
        out_channels: int = 1,
        projection_width: int = 128,
        padding_fraction: float = 0.1,
    ) -> None:
        super().__init__()
        self.padding_fraction = padding_fraction
        self.lift = nn.Conv2d(in_channels + 2, width, 1)
        self.spectral = nn.ModuleList(
            SpectralConv2d(width, width, modes1, modes2) for _ in range(num_layers)
        )
        self.pointwise = nn.ModuleList(nn.Conv2d(width, width, 1) for _ in range(num_layers))
        self.project = nn.Sequential(
            nn.Conv2d(width, projection_width, 1),
            nn.GELU(),
            nn.Conv2d(projection_width, out_channels, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, _, h, w = x.shape
        gx = torch.linspace(0.0, 1.0, h, device=x.device, dtype=x.dtype)
        gy = torch.linspace(0.0, 1.0, w, device=x.device, dtype=x.dtype)
        grid_x, grid_y = torch.meshgrid(gx, gy, indexing="ij")
        grid = torch.stack([grid_x, grid_y]).expand(batch, 2, h, w)
        x = self.lift(torch.cat([x, grid], dim=1))
        pad_h = _padding(h, self.padding_fraction)
        pad_w = _padding(w, self.padding_fraction)
        if pad_h or pad_w:
            x = F.pad(x, (0, pad_w, 0, pad_h))
        last = len(self.spectral) - 1
        for i, (spectral, pointwise) in enumerate(zip(self.spectral, self.pointwise, strict=True)):
            x = spectral(x) + pointwise(x)
            if i < last:
                x = F.gelu(x)
        x = x[..., :h, :w]
        return self.project(x)
