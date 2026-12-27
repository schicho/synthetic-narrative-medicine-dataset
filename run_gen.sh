#!/usr/bin/env bash
set -euo pipefail

MODEL="${MODEL:-nvidia/nemotron-3-nano-4b}"
COUNT=5
RUNS=100
OUT_DIR="data"
CATEGORIES=(
  "metaphor"
  "other_figures_of_speech"
  "non-rhetorical"
)

MODEL_SLUG="${MODEL//\//_}"
MODEL_DIR="${OUT_DIR}/${MODEL_SLUG}"
TIMESTAMP="$(date +%Y%m%d_%H%M%S)"


mkdir -p "$MODEL_DIR"

run_category() {
  local category="$1"
  local output_file="${MODEL_DIR}/${MODEL_SLUG}_${category}_${TIMESTAMP}.csv"

  for run in $(seq 1 "$RUNS"); do
    echo "[$category] run $run/$RUNS (model: $MODEL) -> $output_file"
    uv run narrative-medicine generate "$category" "$COUNT" \
      --model "$MODEL" \
      --output "$output_file"
  done
}

pids=()
for category in "${CATEGORIES[@]}"; do
  run_category "$category" &
  pids+=("$!")
done

status=0
for pid in "${pids[@]}"; do
  if ! wait "$pid"; then
    status=1
  fi
done
exit "$status"
