from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

_CONV: dict[int, type[nn.Module]] = {1: nn.Conv1d, 2: nn.Conv2d}


class _Block(nn.Module):
    def __init__(self, dim: int, in_channels: int, out_channels: int) -> None:
        super().__init__()
        conv = _CONV[dim]
        self.net = nn.Sequential(
            conv(in_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.GELU(),
            conv(out_channels, out_channels, 3, padding=1),
            nn.GroupNorm(min(8, out_channels), out_channels),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.net(x)
        return out


class UNet(nn.Module):
    def __init__(
        self,
        dim: int = 2,
        in_channels: int = 1,
        out_channels: int = 1,
        base_width: int = 32,
        depth: int = 3,
    ) -> None:
        super().__init__()
        if dim not in _CONV:
            raise ValueError(f"dim must be 1 or 2, got {dim}")
        self.dim = dim
        conv = _CONV[dim]
        widths = [base_width * 2**i for i in range(depth + 1)]
        self.encoders = nn.ModuleList()
        channels = in_channels + dim
        for width in widths:
            self.encoders.append(_Block(dim, channels, width))
            channels = width
        self.decoders = nn.ModuleList(
            _Block(dim, widths[i + 1] + widths[i], widths[i]) for i in reversed(range(depth))
        )
        self.head = conv(widths[0], out_channels, 1)

    def _grid(self, x: torch.Tensor) -> torch.Tensor:
        sizes = x.shape[2:]
        axes = [torch.linspace(0.0, 1.0, s, device=x.device, dtype=x.dtype) for s in sizes]
        grid = torch.stack(torch.meshgrid(*axes, indexing="ij"))
        return grid.expand(x.shape[0], *grid.shape)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.cat([x, self._grid(x)], dim=1)
        skips: list[torch.Tensor] = []
        pool = F.avg_pool1d if self.dim == 1 else F.avg_pool2d
        for i, encoder in enumerate(self.encoders):
            x = encoder(x)
            if i < len(self.encoders) - 1:
                skips.append(x)
                x = pool(x, 2, ceil_mode=True)
        mode = "linear" if self.dim == 1 else "bilinear"
        for decoder in self.decoders:
            skip = skips.pop()
            x = F.interpolate(x, size=skip.shape[2:], mode=mode, align_corners=False)
            x = decoder(torch.cat([x, skip], dim=1))
        out: torch.Tensor = self.head(x)
        return out
