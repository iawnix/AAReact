#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${DATASET_ROOT}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
SOURCE_CSV="${SOURCE_CSV:-${DATASET_ROOT}/data/feature_input.csv}"
SDF_PATH="${SDF_PATH:-${DATASET_ROOT}/sdf}"
SAVE_PATH="${SAVE_PATH:-${DATASET_ROOT}/2_raw_features}"

mkdir -p "${SAVE_PATH}"
exec "${PYTHON}" "${PROJECT_ROOT}/src/AHO_calc_raw_features.py" \
  --in_csv "${SOURCE_CSV}" \
  --desc_type all \
  --sdf_path "${SDF_PATH}" \
  --save_path "${SAVE_PATH}"
