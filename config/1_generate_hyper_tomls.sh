#!/usr/bin/env bash
set -euo pipefail

CONFIG_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${CONFIG_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
source "${PROJECT_ROOT}/config/scripts/common.sh"
ACTIVE_CONFIG="${ACTIVE_CONFIG:-${CONFIG_DIR}/active_experiment.toml}"
READER="${CONFIG_DIR}/scripts/experiment_config.py"

mapfile -t TARGETS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field targets)
HYPER_SPLIT_NAME="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field reference_split)"
HYPER_SEED="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field reference_seed)"
HYPER_TEST_SIZE="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field reference_test_size)"
mapfile -t SEARCH_METHODS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field hyper_methods)
CV="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field hyper_cv)"
N_TRIALS="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field hyper_n_trials)"
N_STARTUP_TRIALS="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field hyper_n_startup_trials)"
OBJECTIVE_STD_PENALTY="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field objective_std_penalty)"
TRAIN_GAP_PENALTY="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field train_gap_penalty)"
BATCH_TYPE="train_test"

if [ "$#" -gt 0 ]; then
  printf '[FAIL] This script reads config/active_experiment.toml and accepts no positional arguments.\n' >&2
  exit 2
fi

printf '[INFO] Generate hyper TOML files for reference split %s\n' "${HYPER_SPLIT_NAME}"
for target in "${TARGETS[@]}"; do
  for search_method in "${SEARCH_METHODS[@]}"; do
    "${PYTHON}" "${CONFIG_DIR}/scripts/gen_hyper_toml.py" --active-config "${ACTIVE_CONFIG}" \
      --target "${target}" \
      --seed "${HYPER_SEED}" \
      --test-size "${HYPER_TEST_SIZE}" \
      --split-name "${HYPER_SPLIT_NAME}" \
      --batch-type "${BATCH_TYPE}" \
      --search-method "${search_method}" \
      --cv "${CV}" \
      --n-trials "${N_TRIALS}" \
      --n-startup-trials "${N_STARTUP_TRIALS}" \
      --objective-std-penalty "${OBJECTIVE_STD_PENALTY}" \
      --train-gap-penalty "${TRAIN_GAP_PENALTY}"
  done
done
printf '[OK] Hyper TOML files generated under config/generated/hyper\n'
