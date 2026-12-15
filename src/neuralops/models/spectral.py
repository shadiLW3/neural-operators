from __future__ import annotations

import torch
from torch import nn


def _complex_weight(*shape: int, scale: float) -> nn.Parameter:
    real = torch.rand(*shape) * scale
    imag = torch.rand(*shape) * scale
    return nn.Parameter(torch.complex(real, imag))


class SpectralConv1d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes = modes
        self.weight = _complex_weight(
            in_channels, out_channels, modes, scale=1.0 / (in_channels * out_channels)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        n = x.shape[-1]
        x_ft = torch.fft.rfft(x, norm="forward")
        modes = min(self.modes, x_ft.shape[-1])
        out_ft = x_ft.new_zeros(x.shape[0], self.out_channels, x_ft.shape[-1])
        out_ft[..., :modes] = torch.einsum(
            "bim,iom->bom", x_ft[..., :modes], self.weight[..., :modes]
        )
        return torch.fft.irfft(out_ft, n=n, norm="forward")


class SpectralConv2d(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, modes1: int, modes2: int) -> None:
        super().__init__()
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.modes1 = modes1
        self.modes2 = modes2
        scale = 1.0 / (in_channels * out_channels)
        self.weight_pos = _complex_weight(in_channels, out_channels, modes1, modes2, scale=scale)
        self.weight_neg = _complex_weight(in_channels, out_channels, modes1, modes2, scale=scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, w = x.shape[-2:]
        x_ft = torch.fft.rfft2(x, norm="forward")
        m1 = min(self.modes1, h // 2)
        m2 = min(self.modes2, x_ft.shape[-1])
        out_ft = x_ft.new_zeros(x.shape[0], self.out_channels, h, x_ft.shape[-1])
        out_ft[..., :m1, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[..., :m1, :m2], self.weight_pos[..., :m1, :m2]
        )
        out_ft[..., h - m1 :, :m2] = torch.einsum(
            "bixy,ioxy->boxy", x_ft[..., h - m1 :, :m2], self.weight_neg[..., :m1, :m2]
        )
        return torch.fft.irfft2(out_ft, s=(h, w), norm="forward")
