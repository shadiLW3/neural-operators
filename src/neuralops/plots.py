from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from neuralops.training import load_surrogate, split_dataset
from neuralops.utils import subsample, to_tensor

LABELS = {"fno": "FNO", "unet": "U-Net"}


def _plt() -> Any:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return plt


def plot_resolution_curves(summary: dict[str, Any], pde: str, out_path: Path) -> None:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for row in summary.values():
        if row["pde"] != pde:
            continue
        res = [int(r) for r in row["test_rel_l2"]]
        mean = np.array([s["mean"] for s in row["test_rel_l2"].values()]) * 100
        std = np.array([s["std"] for s in row["test_rel_l2"].values()]) * 100
        label = LABELS.get(row["model"], row["model"])
        ax.errorbar(res, mean, yerr=std, marker="o", capsize=3, label=label)
        ax.axvline(row["train_resolution"], color="0.8", linestyle="--", zorder=0)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("evaluation resolution (grid points per axis)")
    ax.set_ylabel("relative L2 error (%)")
    ax.set_title(f"{pde.capitalize()}: error vs. resolution")
    ax.legend()
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)


def plot_sample(checkpoint: Path, out_path: Path, index: int = 0) -> None:
    plt = _plt()
    surrogate, config = load_surrogate(checkpoint)
    data = split_dataset(config)
    a = data.test_a[index : index + 1]
    u = data.test_u[index : index + 1]
    with torch.no_grad():
        pred = surrogate.predict(to_tensor(a)).squeeze(1).numpy()
    if config.dim == 1:
        x = np.linspace(0, 1, a.shape[-1])
        fig, ax = plt.subplots(figsize=(6, 3.5))
        ax.plot(x, a[0], color="0.6", label="initial condition u(x, 0)")
        ax.plot(x, u[0], label="solver u(x, 1)")
        ax.plot(x, pred[0], "--", label=f"{LABELS.get(config.model, config.model)} prediction")
        ax.set_xlabel("x")
        ax.legend(fontsize=8)
        ax.set_title(f"Burgers, test sample at resolution {a.shape[-1]}")
    else:
        fig, axes = plt.subplots(1, 4, figsize=(13, 3.2))
        panels = [
            (a[0], "coefficient a(x)"),
            (u[0], "solver u(x)"),
            (pred[0], f"{LABELS.get(config.model, config.model)} prediction"),
            (np.abs(pred[0] - u[0]), "absolute error"),
        ]
        for ax, (img, title) in zip(axes, panels, strict=True):
            im = ax.imshow(img, origin="lower", cmap="viridis")
            ax.set_title(title)
            ax.axis("off")
            fig.colorbar(im, ax=ax, fraction=0.046)
        fig.suptitle(
            f"Darcy flow, test sample at resolution {a.shape[-1]} "
            f"(trained at {subsample(a, config.train_stride, 2).shape[-1]})"
        )
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
