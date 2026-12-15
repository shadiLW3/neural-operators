from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np


def save_dataset(path: Path, a: np.ndarray, u: np.ndarray, meta: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, a=a, u=u)
    path.with_suffix(".json").write_text(json.dumps(meta, indent=2))


def load_dataset(path: Path) -> tuple[np.ndarray, np.ndarray]:
    with np.load(path) as data:
        return data["a"], data["u"]
