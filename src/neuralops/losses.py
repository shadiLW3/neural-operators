from __future__ import annotations

import torch


def relative_l2_per_sample(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    diff = (pred - target).flatten(1).norm(dim=1)
    ref = target.flatten(1).norm(dim=1).clamp_min(1e-12)
    return diff / ref


def relative_l2(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return relative_l2_per_sample(pred, target).mean()
