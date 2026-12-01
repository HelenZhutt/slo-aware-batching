#!/usr/bin/env bash
set -euo pipefail

repo_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$repo_dir"

dataset="data/ShareGPT.json"
result_root="benchmark-results/poster"
figure_root="figures/poster"

run_model() {
  local model="$1"
  local destination="${result_root}/${model}/main"
  local marker="${destination}/.complete"

  if [[ -f "$marker" ]]; then
    echo "Skipping completed poster matrix for ${model}"
    return
  fi

  python -u experiment_suite.py main \
    --dataset "$dataset" \
    --calibration "calibration/${model}.json" \
    --main-loads 0.75 1.0 1.1 \
    --seeds 0 1 2 \
    --slo-tpot-target token \
    --num-requests 10 \
    --output-dir "$result_root"

  mkdir -p "${figure_root}/${model}/main"
  python -u plots.py \
    --summary "${destination}/summary.csv" \
    --output-dir "${figure_root}/${model}/main" \
    --format png
  python -u plots.py \
    --summary "${destination}/summary.csv" \
    --output-dir "${figure_root}/${model}/main" \
    --format pdf
  touch "$marker"
}

for model in gpt2 gpt2-medium; do
  python -u experiment_suite.py main \
    --dataset "$dataset" \
    --calibration "calibration/${model}.json" \
    --main-loads 0.75 1.0 1.1 \
    --seeds 0 1 2 \
    --slo-tpot-target token \
    --num-requests 10 \
    --output-dir "$result_root" \
    --dry-run
done

# Finish GPT-2 first so a complete poster-quality model is available early.
run_model gpt2
run_model gpt2-medium

echo "All poster GPU experiments and figures completed."
