from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ExperimentConfig:
    name: str
    pde: str
    model: str
    data: str
    n_train: int = 1000
    n_test: int = 200
    train_stride: int = 1
    eval_strides: list[int] = field(default_factory=lambda: [1])
    epochs: int = 500
    batch_size: int = 20
    lr: float = 1e-3
    weight_decay: float = 1e-4
    eval_every: int = 25
    seed: int = 0
    model_kwargs: dict[str, Any] = field(default_factory=dict)

    @property
    def dim(self) -> int:
        if self.pde == "burgers":
            return 1
        if self.pde == "darcy":
            return 2
        raise ValueError(f"unknown pde {self.pde!r}")

    @classmethod
    def from_json(cls, path: Path | str) -> ExperimentConfig:
        return cls(**json.loads(Path(path).read_text()))

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)
