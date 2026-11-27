#!/usr/bin/env bash
set -euo pipefail

TRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${TRAIN_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
source "${PROJECT_ROOT}/config/scripts/common.sh"
PRIMARY_SEED="${PRIMARY_SEED:-$(field primary_seed)}"
PRIMARY_TEST_SIZE="${PRIMARY_TEST_SIZE:-$(field primary_test_size)}"

cd "${PROJECT_ROOT}"
exec "${PYTHON}" "${TRAIN_DIR}/script/plot_train_metrics.py" \
  --input "${INPUT_CSV:-${ANALYSIS_ROOT}/train_metrics/training_metrics.csv}" \
  --output-dir "${OUTPUT_DIR:-${ANALYSIS_ROOT}/train_metrics}" \
  --primary-seed "${PRIMARY_SEED}" \
  --primary-test-size "${PRIMARY_TEST_SIZE}" \
  "$@"
