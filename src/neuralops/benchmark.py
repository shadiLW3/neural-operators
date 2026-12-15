from __future__ import annotations

import json
import statistics
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from neuralops.data.burgers import solve_burgers
from neuralops.data.darcy import solve_darcy
from neuralops.training import load_surrogate, split_dataset
from neuralops.utils import subsample, to_tensor


def _time(fn: Callable[[], object], repeats: int) -> float:
    fn()
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - start)
    return statistics.median(samples)


def benchmark_checkpoint(
    checkpoint: Path, num_samples: int = 50, repeats: int = 5
) -> dict[str, Any]:
    surrogate, config = load_surrogate(checkpoint)
    data = split_dataset(config)
    dim = config.dim
    a_full = data.test_a[:num_samples].astype(np.float64)
    stride = config.train_stride
    a_low = subsample(a_full, stride, dim)
    x_low = to_tensor(a_low)
    x_full = to_tensor(a_full)

    meta = json.loads(Path(config.data).with_suffix(".json").read_text())["config"]

    if config.pde == "burgers":

        def solver() -> None:
            solve_burgers(a_full, meta["viscosity"], meta["final_time"], meta["dt"])
    else:

        def solver() -> None:
            for sample in a_full:
                solve_darcy(sample, meta["forcing"])

    torch.set_grad_enabled(False)
    results = {
        "name": config.name,
        "num_samples": num_samples,
        "solver_resolution": int(a_full.shape[-1]),
        "solver_ms_per_sample": 1e3 * _time(solver, max(1, repeats // 2)) / num_samples,
        "model_ms_per_sample_batched_train_res": 1e3
        * _time(lambda: surrogate.predict(x_low, batch_size=num_samples), repeats)
        / num_samples,
        "model_ms_per_sample_batched_full_res": 1e3
        * _time(lambda: surrogate.predict(x_full, batch_size=num_samples), repeats)
        / num_samples,
        "model_ms_single_full_res": 1e3 * _time(lambda: surrogate.predict(x_full[:1]), repeats),
        "num_threads": torch.get_num_threads(),
    }
    torch.set_grad_enabled(True)
    return results
