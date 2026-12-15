from __future__ import annotations

from typing import Any

from torch import nn

from neuralops.models.fno import FNO1d, FNO2d
from neuralops.models.unet import UNet


def build_model(name: str, dim: int, **kwargs: Any) -> nn.Module:
    if name == "fno":
        return FNO1d(**kwargs) if dim == 1 else FNO2d(**kwargs)
    if name == "unet":
        return UNet(dim=dim, **kwargs)
    raise ValueError(f"unknown model {name!r}")


def count_parameters(model: nn.Module) -> int:
    total = 0
    for p in model.parameters():
        total += p.numel() * (2 if p.is_complex() else 1)
    return total
