# neural-operators

[![CI](https://github.com/shadiLW3/neural-operators/actions/workflows/ci.yml/badge.svg)](https://github.com/shadiLW3/neural-operators/actions/workflows/ci.yml)

Fourier Neural Operators (FNO) implemented from scratch in PyTorch, trained as fast surrogates for partial differential equations and benchmarked against a U-Net baseline and the numerical solvers that produced the data.

Everything is self-contained. The training data comes from solvers in this repo (a pseudo-spectral Burgers solver and a finite-difference Darcy solver), each checked against analytic solutions or refined grids in the test suite. There are no downloads and no pretrained weights, and the whole study runs on a laptop CPU.

![Burgers error vs resolution](results/burgers_resolution.png)

## Why neural operators

A standard CNN learns a map between fixed-size arrays. A neural operator learns a map between *functions*: the spectral convolution acts on a truncated set of Fourier modes, so the same weights can be applied to an input sampled at any resolution. This repo measures that claim directly by training at one resolution and evaluating zero-shot at others.

## Results

All numbers come from `scripts/reproduce.sh`: 1,000 training and 200 held-out test samples per problem, 3 seeds per model, mean ± standard deviation. The metric is relative L2 error, `||pred - true|| / ||true||`, averaged over test samples. Per-run metrics and training curves are in [`results/runs/`](results/runs), and the aggregated tables, benchmark files and figures are in [`results/`](results).

### 1D viscous Burgers equation

`u_t + u u_x = 0.01 u_xx` on the periodic unit interval. The task is to map the initial condition `u(x, 0)` to the solution `u(x, 1)`. Initial conditions are Gaussian random fields with covariance `625(-Δ + 25I)^-2`. The solver runs at 1,024 points, and models train on data subsampled to 256 points.

| Model | Params | 128 pts | **256 pts (train)** | 512 pts | 1024 pts |
|---|---:|---:|---:|---:|---:|
| FNO | 549,569 | 0.20% ± 0.01% | **0.20% ± 0.01%** | 0.20% ± 0.01% | 0.20% ± 0.01% |
| U-Net | 652,641 | 30.53% ± 3.26% | **2.37% ± 0.22%** | 23.43% ± 4.56% | 35.13% ± 6.59% |

With fewer parameters, the FNO is about 12x more accurate than the U-Net at the training resolution, and its error stays flat across an 8x range of resolutions. The U-Net's 3x3 kernels are tied to the grid spacing, so its error grows by an order of magnitude as soon as the grid changes.

### 2D Darcy flow

`-∇·(a(x) ∇u(x)) = 1` on the unit square with zero boundary values. The task is to map the piecewise-constant permeability `a(x)` (12 or 3, from a thresholded Gaussian random field) to the pressure `u(x)`. The solver runs at 85x85, and models train on data subsampled to 43x43.

| Model | Params | 22x22 | **43x43 (train)** | 85x85 |
|---|---:|---:|---:|---:|
| FNO | 2,368,001 | 9.77% ± 0.35% | **1.21% ± 0.01%** | 2.55% ± 0.21% |
| U-Net | 1,097,665 | 23.33% ± 1.05% | **0.86% ± 0.01%** | 28.07% ± 1.40% |

On Darcy, the U-Net is *more* accurate at the resolution it was trained on (0.86% vs 1.21%). Evaluated zero-shot at 2x resolution, the FNO's error is 11x lower (2.55% vs 28.07%). Both models degrade at 22x22, where subsampling aliases the discontinuous coefficient field and keeps fewer Fourier modes than the FNO was trained with.

![Darcy sample](results/darcy_fno_sample.png)

### Speed against the numerical solvers

Median wall time per sample on a 4-vCPU Intel Xeon cloud VM (2.1 GHz), PyTorch CPU, 4 threads, 50 test samples, predicting at the solver's own resolution:

| Problem | Solver | FNO, batched | FNO, single sample | Speedup (batched) |
|---|---:|---:|---:|---:|
| Burgers, 1024 pts | 51.9 ms | 1.44 ms | 4.45 ms | 36x |
| Darcy, 85x85 | 19.3 ms | 15.96 ms | 10.70 ms | 1.2x |

The FNO is 36x faster than the Burgers solver, which needs 1,000 stiff time steps. On Darcy at 85x85, a sparse direct solve is already cheap, so there is no meaningful speedup at this size. The benefit of an operator surrogate grows with grid size and with time-dependent problems. Single-thread numbers are in `results/benchmark_*_threads1.json`.

## What is implemented

- `neuralops.models.spectral`: 1D and 2D spectral convolutions (complex weights on the lowest Fourier modes, `rfft`/`irfft`), with tests proving discretization invariance on band-limited inputs.
- `neuralops.models.fno`: FNO1d and FNO2d with lifting and projection layers, coordinate features, and domain padding for non-periodic problems. The padding rounds up to FFT-friendly sizes (2^a 3^b 5^c). On the 43x43 grid this made each training step about 2.6x faster than padding to 47x47, a prime size.
- `neuralops.models.unet`: a dimension-generic U-Net baseline (1D or 2D) with GroupNorm and skip connections.
- `neuralops.data`: Gaussian random field samplers, a Burgers solver (integrating-factor RK4 with 2/3 dealiasing), and a Darcy solver (5-point finite differences, sparse LU).
- `neuralops.training`: AdamW with a one-cycle schedule, relative L2 loss on decoded outputs, seeded data loading, checkpoints, per-epoch history, and multi-resolution evaluation (mean, median and 95th percentile error).
- `neuralops.benchmark`, `neuralops.summarize`, `neuralops.plots`: solver vs. model timing, aggregation across seeds, and figures.

### Solver verification

The tests check the data generators, not only the models:

- Darcy matches the analytic series solution of the Poisson problem to under 0.2% and shows second-order convergence.
- Burgers conserves the mean, dissipates energy, and agrees between 512 and 1,024 points to under 0.1% relative error.

At the settings used here, the 1,024-point Burgers solution differs from a 4,096-point, 4x smaller time step reference by at most 0.0025%. The 85x85 Darcy solution differs from a 169x169 solve by 0.2% to 0.8%, which sets the floor on what "ground truth" means for the Darcy numbers above.

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -e ".[dev]"

neuralops generate burgers --out data/burgers.npz
neuralops train --config configs/burgers_fno.json --seed 0
neuralops summarize --runs runs --out results
```

Reproduce every number and figure in this README (about 75 minutes on 4 CPU cores):

```bash
JOBS=4 SEEDS="0 1 2" bash scripts/reproduce.sh
```

Run the checks that CI runs:

```bash
ruff check . && ruff format --check . && mypy src && pytest -q
```

## Project layout

```
configs/                 experiment configs (JSON)
scripts/reproduce.sh     data generation, 12 training runs, benchmarks, figures
src/neuralops/
  data/                  random fields, Burgers and Darcy solvers, dataset I/O
  models/                spectral convolutions, FNO1d/FNO2d, U-Net
  training.py            training loop, evaluation, checkpoint loading
  benchmark.py           solver vs. surrogate timing
  summarize.py, plots.py aggregation and figures
  cli.py                 `neuralops` command line
tests/                   solver, model, loss and end-to-end tests
results/                 measured tables, benchmark JSON, figures
```

## References

- Z. Li et al., "Fourier Neural Operator for Parametric Partial Differential Equations," ICLR 2021.
- O. Ronneberger, P. Fischer, T. Brox, "U-Net: Convolutional Networks for Biomedical Image Segmentation," MICCAI 2015.

## License

MIT
