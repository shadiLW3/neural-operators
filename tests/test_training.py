import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from neuralops.benchmark import benchmark_checkpoint
from neuralops.cli import main
from neuralops.config import ExperimentConfig
from neuralops.data import BurgersConfig, generate_burgers, save_dataset
from neuralops.summarize import summarize_runs, to_markdown
from neuralops.training import load_surrogate, train


def _make_dataset(tmp_path: Path) -> Path:
    config = BurgersConfig(num_samples=40, n=128, dt=2e-3)
    a, u, seconds = generate_burgers(config)
    path = tmp_path / "burgers.npz"
    save_dataset(
        path, a, u, {"pde": "burgers", "config": asdict(config), "solver_seconds": seconds}
    )
    return path


def _config(data: Path, **overrides: object) -> ExperimentConfig:
    base = {
        "name": "tiny",
        "pde": "burgers",
        "model": "fno",
        "data": str(data),
        "n_train": 32,
        "n_test": 8,
        "train_stride": 2,
        "eval_strides": [2, 1],
        "epochs": 30,
        "batch_size": 8,
        "lr": 0.005,
        "eval_every": 10,
        "model_kwargs": {"modes": 8, "width": 16, "num_layers": 2},
    }
    base.update(overrides)
    return ExperimentConfig(**base)


def test_training_end_to_end(tmp_path: Path) -> None:
    data = _make_dataset(tmp_path)
    run_dir = tmp_path / "runs" / "tiny" / "seed0"
    metrics = train(_config(data), run_dir, verbose=False)

    history = np.genfromtxt(run_dir / "history.csv", delimiter=",", names=True)
    assert history["train_rel_l2"][-1] < 0.5 * history["train_rel_l2"][0]
    assert [row["resolution"] for row in metrics["test"]] == [64, 128]
    assert all(np.isfinite(row["rel_l2_mean"]) for row in metrics["test"])

    surrogate, config = load_surrogate(run_dir / "checkpoint.pt")
    assert config.name == "tiny"
    assert surrogate.predict(torch.zeros(1, 1, 64)).shape == (1, 1, 64)

    summary = summarize_runs(tmp_path / "runs")
    assert summary["tiny"]["test_rel_l2"]["64"]["n"] == 1
    assert "zero-shot" in to_markdown(summary)

    bench = benchmark_checkpoint(run_dir / "checkpoint.pt", num_samples=4, repeats=1)
    assert bench["solver_ms_per_sample"] > 0


def test_training_is_reproducible(tmp_path: Path) -> None:
    data = _make_dataset(tmp_path)
    config = _config(data, epochs=3, model="unet", model_kwargs={"base_width": 4, "depth": 2})
    first = train(config, tmp_path / "a", verbose=False)
    second = train(config, tmp_path / "b", verbose=False)
    assert first["test"] == second["test"]


def test_cli_generate_and_train(tmp_path: Path) -> None:
    data = tmp_path / "d.npz"
    main(["generate", "darcy", "--out", str(data), "--num-samples", "6", "--resolution", "17"])
    config = {
        "name": "cli",
        "pde": "darcy",
        "model": "fno",
        "data": str(data),
        "n_train": 4,
        "n_test": 2,
        "train_stride": 2,
        "eval_strides": [2, 1],
        "epochs": 1,
        "batch_size": 2,
        "model_kwargs": {"modes1": 3, "modes2": 3, "width": 4, "num_layers": 1},
    }
    config_path = tmp_path / "c.json"
    config_path.write_text(json.dumps(config))
    main(["train", "--config", str(config_path), "--runs", str(tmp_path / "runs")])
    assert (tmp_path / "runs" / "cli" / "seed0" / "metrics.json").exists()
