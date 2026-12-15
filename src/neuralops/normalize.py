from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class ScalarNormalizer:
    mean: float
    std: float

    @classmethod
    def fit(cls, x: torch.Tensor) -> ScalarNormalizer:
        return cls(mean=float(x.mean()), std=float(x.std().clamp_min(1e-8)))

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return (x - self.mean) / self.std

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.std + self.mean

    def to_dict(self) -> dict[str, float]:
        return {"mean": self.mean, "std": self.std}
