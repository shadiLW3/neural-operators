from __future__ import annotations

import json
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Any


def _mean_std(values: list[float]) -> dict[str, float]:
    return {
        "mean": statistics.fmean(values),
        "std": statistics.stdev(values) if len(values) > 1 else 0.0,
        "n": len(values),
    }


def summarize_runs(runs_dir: Path) -> dict[str, Any]:
    grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for path in sorted(runs_dir.glob("*/seed*/metrics.json")):
        metrics = json.loads(path.read_text())
        grouped[metrics["name"]].append(metrics)
    summary: dict[str, Any] = {}
    for name, runs in grouped.items():
        by_res: dict[int, list[float]] = defaultdict(list)
        for run in runs:
            for row in run["test"]:
                by_res[row["resolution"]].append(row["rel_l2_mean"])
        summary[name] = {
            "pde": runs[0]["pde"],
            "model": runs[0]["model"],
            "parameters": runs[0]["parameters"],
            "train_resolution": runs[0]["train_resolution"],
            "seeds": sorted(run["seed"] for run in runs),
            "train_minutes": _mean_std([run["train_seconds"] / 60 for run in runs]),
            "test_rel_l2": {str(res): _mean_std(vals) for res, vals in sorted(by_res.items())},
        }
    return summary


def to_markdown(summary: dict[str, Any]) -> str:
    lines = [
        "| Experiment | Params | Train res | Test res | Relative L2 error (mean ± std) | Seeds |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for name, row in summary.items():
        for res, stats in row["test_rel_l2"].items():
            marker = "" if int(res) == row["train_resolution"] else " (zero-shot)"
            lines.append(
                f"| {name} | {row['parameters']:,} | {row['train_resolution']} | {res}{marker} | "
                f"{100 * stats['mean']:.2f}% ± {100 * stats['std']:.2f}% | {stats['n']} |"
            )
    return "\n".join(lines) + "\n"
