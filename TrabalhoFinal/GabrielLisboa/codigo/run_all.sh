#!/bin/bash
# Trains and evaluates every model in both regions, then measures the inference cost and builds
# the tables and figures of the paper. Trainings already done are skipped.
#
#   ./run_all.sh                 all models
#   ./run_all.sh mlp kan         only these models (cost and analysis are skipped)
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")"
PYTHON="${PYTHON:-python}"
MODELS=("$@")
[ ${#MODELS[@]} -gt 0 ] || MODELS=(mlp_rings mlp kan cnn1d ftt)

for model in "${MODELS[@]}"; do
    for region in barrel crack; do
        "$PYTHON" train.py --model "$model" --region "$region"
        "$PYTHON" evaluate.py --model "$model" --region "$region"
    done
done

if [ $# -eq 0 ]; then
    "$PYTHON" measure_cost.py
    "$PYTHON" analysis.py
fi
