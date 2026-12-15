from __future__ import annotations

import random

import numpy as np
import torch


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def subsample(x: np.ndarray, stride: int, dim: int) -> np.ndarray:
    if dim == 1:
        return x[:, ::stride]
    return x[:, ::stride, ::stride]


def to_tensor(x: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).unsqueeze(1)
