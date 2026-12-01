#!/usr/bin/env bash
set -euo pipefail

# Run from the repository root on the calibrated NVIDIA GPU host.
repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

dataset="data/ShareGPT.json"
result_root="benchmark-results/final"
figure_root="figures/final"

python -u calibrate.py \
  --unloaded-summary calibration/gpt2-medium/unloaded/summary.csv \
  --capacity-summary calibration/gpt2-medium/capacity/summary.csv \
  --budget-summary calibration/gpt2-medium/budget/summary.csv \
  --output calibration/gpt2-medium.json

for model in gpt2 gpt2-medium; do
  python -u experiment_suite.py all \
    --dataset "$dataset" \
    --calibration "calibration/${model}.json" \
    --output-dir "$result_root" \
    --dry-run
done

run_experiment() {
  local model="$1"
  local experiment="$2"
  local requests="$3"
  local destination="${result_root}/${model}/${experiment}"
  local marker="${destination}/.complete"

  if [[ -f "$marker" ]]; then
    echo "Skipping completed ${model}/${experiment}"
    return
  fi

  python -u experiment_suite.py "$experiment" \
    --dataset "$dataset" \
    --calibration "calibration/${model}.json" \
    --num-requests "$requests" \
    --output-dir "$result_root"

  mkdir -p "${figure_root}/${model}/${experiment}"
  python -u plots.py \
    --summary "${destination}/summary.csv" \
    --output-dir "${figure_root}/${model}/${experiment}" \
    --format png
  python -u plots.py \
    --summary "${destination}/summary.csv" \
    --output-dir "${figure_root}/${model}/${experiment}" \
    --format pdf
  touch "$marker"
}

# Preserve every system/load/seed configuration. Ten requests are used for the
# primary matrix; five are used for secondary analyses to fit the $150 credit.
for model in gpt2 gpt2-medium; do
  run_experiment "$model" main 10
  run_experiment "$model" bursty 5
  run_experiment "$model" budget 5
  run_experiment "$model" slo-tightness 5
  run_experiment "$model" adaptive-ablation 5
done

echo "All final GPU experiments and figures completed."
