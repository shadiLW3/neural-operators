from __future__ import annotations

import csv
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from neuralops.config import ExperimentConfig
from neuralops.data.io import load_dataset
from neuralops.losses import relative_l2, relative_l2_per_sample
from neuralops.models import build_model, count_parameters
from neuralops.normalize import ScalarNormalizer
from neuralops.utils import seed_everything, subsample, to_tensor


@dataclass
class Surrogate:
    model: nn.Module
    x_norm: ScalarNormalizer
    y_norm: ScalarNormalizer

    @torch.no_grad()
    def predict(self, a: torch.Tensor, batch_size: int = 100) -> torch.Tensor:
        self.model.eval()
        outputs = [
            self.y_norm.decode(self.model(self.x_norm.encode(chunk)))
            for chunk in a.split(batch_size)
        ]
        return torch.cat(outputs)


@dataclass
class SplitData:
    train_a: np.ndarray
    train_u: np.ndarray
    test_a: np.ndarray
    test_u: np.ndarray


def split_dataset(config: ExperimentConfig) -> SplitData:
    a, u = load_dataset(Path(config.data))
    needed = config.n_train + config.n_test
    if a.shape[0] < needed:
        raise ValueError(f"dataset has {a.shape[0]} samples, config needs {needed}")
    return SplitData(
        train_a=a[: config.n_train],
        train_u=u[: config.n_train],
        test_a=a[-config.n_test :],
        test_u=u[-config.n_test :],
    )


def evaluate_resolution(
    surrogate: Surrogate, a: np.ndarray, u: np.ndarray, stride: int, dim: int
) -> dict[str, float]:
    x = to_tensor(subsample(a, stride, dim))
    y = to_tensor(subsample(u, stride, dim))
    errors = relative_l2_per_sample(surrogate.predict(x), y).numpy()
    return {
        "resolution": int(x.shape[-1]),
        "rel_l2_mean": float(errors.mean()),
        "rel_l2_median": float(np.median(errors)),
        "rel_l2_p95": float(np.quantile(errors, 0.95)),
    }


def train(config: ExperimentConfig, out_dir: Path, verbose: bool = True) -> dict[str, Any]:
    seed_everything(config.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    data = split_dataset(config)
    dim = config.dim
    train_x = to_tensor(subsample(data.train_a, config.train_stride, dim))
    train_y = to_tensor(subsample(data.train_u, config.train_stride, dim))
    test_x = to_tensor(subsample(data.test_a, config.train_stride, dim))
    test_y = to_tensor(subsample(data.test_u, config.train_stride, dim))

    x_norm = ScalarNormalizer.fit(train_x)
    y_norm = ScalarNormalizer.fit(train_y)
    model = build_model(config.model, dim, **config.model_kwargs)
    surrogate = Surrogate(model, x_norm, y_norm)

    loader = DataLoader(
        TensorDataset(x_norm.encode(train_x), train_y),
        batch_size=config.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(config.seed),
    )
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=config.lr, total_steps=config.epochs * len(loader)
    )

    history: list[dict[str, float]] = []
    start = time.perf_counter()
    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = relative_l2(y_norm.decode(model(xb)), yb)
            loss.backward()
            optimizer.step()
            scheduler.step()
            running += loss.item() * xb.shape[0]
        row = {"epoch": epoch, "train_rel_l2": running / train_x.shape[0]}
        if epoch % config.eval_every == 0 or epoch == config.epochs:
            row["test_rel_l2"] = float(relative_l2(surrogate.predict(test_x), test_y))
            if verbose:
                print(
                    f"[{config.name} seed={config.seed}] epoch {epoch:4d} "
                    f"train {row['train_rel_l2']:.4f} test {row['test_rel_l2']:.4f}",
                    flush=True,
                )
        history.append(row)
    train_seconds = time.perf_counter() - start

    resolutions = [
        evaluate_resolution(surrogate, data.test_a, data.test_u, stride, dim)
        for stride in config.eval_strides
    ]
    metrics: dict[str, Any] = {
        "name": config.name,
        "pde": config.pde,
        "model": config.model,
        "seed": config.seed,
        "parameters": count_parameters(model),
        "train_resolution": int(train_x.shape[-1]),
        "train_seconds": train_seconds,
        "final_train_rel_l2": history[-1]["train_rel_l2"],
        "test": resolutions,
        "torch_version": torch.__version__,
        "num_threads": torch.get_num_threads(),
    }
    torch.save(
        {
            "config": config.to_dict(),
            "state_dict": model.state_dict(),
            "x_norm": x_norm.to_dict(),
            "y_norm": y_norm.to_dict(),
        },
        out_dir / "checkpoint.pt",
    )
    (out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (out_dir / "history.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["epoch", "train_rel_l2", "test_rel_l2"])
        writer.writeheader()
        writer.writerows(history)
    return metrics


def load_surrogate(checkpoint_path: Path) -> tuple[Surrogate, ExperimentConfig]:
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config = ExperimentConfig(**payload["config"])
    model = build_model(config.model, config.dim, **config.model_kwargs)
    model.load_state_dict(payload["state_dict"])
    surrogate = Surrogate(
        model, ScalarNormalizer(**payload["x_norm"]), ScalarNormalizer(**payload["y_norm"])
    )
    return surrogate, config
