#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-llama-3.2-3b-instruct}"
COUNT=10
RUNS=50
OUT_DIR="data"
CATEGORIES=(
  "metaphor"
  "other_figures_of_speech"
  "non-rhetorical"
)

MODEL_SLUG="${MODEL//\//_}"
MODEL_DIR="${OUT_DIR}/${MODEL_SLUG}"

mkdir -p "$MODEL_DIR"

run_category() {
  local category="$1"

  for run in $(seq 1 "$RUNS"); do
    echo "[$category] run $run/$RUNS (model: $MODEL)"
    uv run narrative-medicine generate "$category" "$COUNT" \
      --model "$MODEL" \
      --output "${MODEL_DIR}/${MODEL_SLUG}_${category}_run${run}.csv"
  done
}

for category in "${CATEGORIES[@]}"; do
  run_category "$category"
done
