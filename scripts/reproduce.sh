#!/usr/bin/env bash
set -euo pipefail

JOBS="${JOBS:-4}"
SEEDS="${SEEDS:-0 1 2}"

neuralops generate burgers --out data/burgers.npz
neuralops generate darcy --out data/darcy.npz

mkdir -p logs

for config in darcy_unet darcy_fno burgers_unet burgers_fno; do
  for seed in $SEEDS; do
    echo "$config $seed"
  done
done | xargs -P "$JOBS" -L 1 sh -c 'neuralops train --config "configs/$0.json" --seed "$1" --threads 1 > "logs/$0_seed$1.log" 2>&1'

neuralops summarize --runs runs --out results
for threads in 1 4; do
  for name in burgers_fno burgers_unet darcy_fno darcy_unet; do
    neuralops benchmark --checkpoint "runs/$name/seed0/checkpoint.pt" --threads "$threads" \
      --out "results/benchmark_${name}_threads${threads}.json"
  done
done
neuralops plot --out results --samples runs/darcy_fno/seed0/checkpoint.pt runs/burgers_fno/seed0/checkpoint.pt

for run in runs/*/seed*; do
  mkdir -p "results/$run"
  cp "$run/metrics.json" "$run/history.csv" "results/$run/"
done
