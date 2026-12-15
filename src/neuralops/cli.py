from __future__ import annotations

import argparse
import json
from dataclasses import asdict, replace
from pathlib import Path

import torch

from neuralops.benchmark import benchmark_checkpoint
from neuralops.config import ExperimentConfig
from neuralops.data import (
    BurgersConfig,
    DarcyConfig,
    generate_burgers,
    generate_darcy,
    save_dataset,
)
from neuralops.summarize import summarize_runs, to_markdown
from neuralops.training import train


def _generate(args: argparse.Namespace) -> None:
    config: BurgersConfig | DarcyConfig
    if args.pde == "burgers":
        config = BurgersConfig(
            num_samples=args.num_samples, n=args.resolution or 1024, seed=args.seed
        )
        a, u, seconds = generate_burgers(config)
    else:
        config = DarcyConfig(num_samples=args.num_samples, s=args.resolution or 85, seed=args.seed)
        a, u, seconds = generate_darcy(config)
    meta = {"pde": args.pde, "config": asdict(config), "solver_seconds": seconds}
    save_dataset(Path(args.out), a, u, meta)
    print(f"wrote {args.out}: a{tuple(a.shape)} u{tuple(u.shape)} in {seconds:.1f}s")


def _train(args: argparse.Namespace) -> None:
    if args.threads:
        torch.set_num_threads(args.threads)
    config = ExperimentConfig.from_json(args.config)
    overrides = {}
    if args.seed is not None:
        overrides["seed"] = args.seed
    if args.epochs is not None:
        overrides["epochs"] = args.epochs
    config = replace(config, **overrides)
    out_dir = Path(args.runs) / config.name / f"seed{config.seed}"
    metrics = train(config, out_dir)
    print(json.dumps(metrics["test"], indent=2))


def _benchmark(args: argparse.Namespace) -> None:
    if args.threads:
        torch.set_num_threads(args.threads)
    results = benchmark_checkpoint(Path(args.checkpoint), num_samples=args.num_samples)
    print(json.dumps(results, indent=2))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(results, indent=2))


def _summarize(args: argparse.Namespace) -> None:
    summary = summarize_runs(Path(args.runs))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    (out / "summary.md").write_text(to_markdown(summary))
    print(to_markdown(summary))


def _plot(args: argparse.Namespace) -> None:
    from neuralops.plots import plot_resolution_curves, plot_sample

    out = Path(args.out)
    summary = json.loads((out / "summary.json").read_text())
    for pde in sorted({row["pde"] for row in summary.values()}):
        plot_resolution_curves(summary, pde, out / f"{pde}_resolution.png")
    for checkpoint in args.samples:
        name = Path(checkpoint).parent.parent.name
        plot_sample(Path(checkpoint), out / f"{name}_sample.png")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="neuralops")
    sub = parser.add_subparsers(dest="command", required=True)

    gen = sub.add_parser("generate", help="solve a PDE family and save (input, solution) pairs")
    gen.add_argument("pde", choices=["burgers", "darcy"])
    gen.add_argument("--out", required=True)
    gen.add_argument("--num-samples", type=int, default=1200)
    gen.add_argument("--resolution", type=int, default=None)
    gen.add_argument("--seed", type=int, default=0)
    gen.set_defaults(func=_generate)

    tr = sub.add_parser("train", help="train a surrogate from a JSON config")
    tr.add_argument("--config", required=True)
    tr.add_argument("--runs", default="runs")
    tr.add_argument("--seed", type=int, default=None)
    tr.add_argument("--epochs", type=int, default=None)
    tr.add_argument("--threads", type=int, default=0)
    tr.set_defaults(func=_train)

    bench = sub.add_parser("benchmark", help="time a trained surrogate against the solver")
    bench.add_argument("--checkpoint", required=True)
    bench.add_argument("--num-samples", type=int, default=50)
    bench.add_argument("--threads", type=int, default=0)
    bench.add_argument("--out", default=None)
    bench.set_defaults(func=_benchmark)

    summ = sub.add_parser("summarize", help="aggregate metrics across seeds")
    summ.add_argument("--runs", default="runs")
    summ.add_argument("--out", default="results")
    summ.set_defaults(func=_summarize)

    plot = sub.add_parser("plot", help="make figures from a summary and checkpoints")
    plot.add_argument("--out", default="results")
    plot.add_argument("--samples", nargs="*", default=[])
    plot.set_defaults(func=_plot)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
