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
mapfile -t SEARCH_METHODS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field train_methods)
mapfile -t SEEDS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field seeds)
mapfile -t TEST_SIZES < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field test_sizes)
CV="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field hyper_cv)"
mapfile -t MODELS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field models)
mapfile -t DESCRIPTORS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field descriptors)
BATCH_TYPE="train_test"

TARGET_FILTER="${TARGET_FILTER:-}"
SEARCH_FILTER="${SEARCH_FILTER:-}"
MODEL_FILTER="${MODEL_FILTER:-}"
DESCRIPTOR_FILTER="${DESCRIPTOR_FILTER:-}"
SEED_FILTER="${SEED_FILTER:-}"

selected_or_all() {
  local value="$1"
  local filter="$2"
  [[ -z "${filter}" || "${value}" == "${filter}" ]]
}

if [[ -n "${MODEL_FILTER}" ]]; then MODELS=("${MODEL_FILTER}"); fi
if [[ -n "${DESCRIPTOR_FILTER}" ]]; then DESCRIPTORS=("${DESCRIPTOR_FILTER}"); fi
split_name_for() { printf 'seed_%s_test_%s' "$1" "${2//./-}"; }

for target in "${TARGETS[@]}"; do
  selected_or_all "${target}" "${TARGET_FILTER}" || continue
  for search_method in "${SEARCH_METHODS[@]}"; do
    selected_or_all "${search_method}" "${SEARCH_FILTER}" || continue
    for model in "${MODELS[@]}"; do
      selected_or_all "${model}" "${MODEL_FILTER}" || continue
      for descriptor in "${DESCRIPTORS[@]}"; do
        selected_or_all "${descriptor}" "${DESCRIPTOR_FILTER}" || continue
        log_name="${model}_${descriptor}"
        if [ "${target}" = "ddg" ]; then
          log_name="${log_name}_ddg"
        fi
        log_fp="${RUN_ROOT}/hyper/${HYPER_SPLIT_NAME}/${search_method}/logs/${log_name}_${HYPER_SPLIT_NAME}_cv_${CV}_hyper.log"
        if [ ! -s "${log_fp}" ]; then
          printf '[FAIL] Missing hyperparameter log: %s\n' "${log_fp}" >&2
          printf '[FAIL] Run train/0_run_hyper_search.sh first.\n' >&2
          exit 1
        fi
      done
    done
    for seed in "${SEEDS[@]}"; do
      if [[ -n "${SEED_FILTER}" && "${seed}" != "${SEED_FILTER}" ]]; then continue; fi
      for test_size in "${TEST_SIZES[@]}"; do
        split_name="$(split_name_for "${seed}" "${test_size}")"
        "${PYTHON}" "${CONFIG_DIR}/scripts/gen_train_toml.py" --active-config "${ACTIVE_CONFIG}" \
          --target "${target}" \
          --hyper-split-name "${HYPER_SPLIT_NAME}" \
          --search-method "${search_method}" \
          --train-split-name "${split_name}" \
          --seed "${seed}" \
          --test-size "${test_size}" \
          --batch-type "${BATCH_TYPE}" \
          --cv "${CV}" \
          --models "${MODELS[@]}" \
          --descriptors "${DESCRIPTORS[@]}"
      done
    done
  done
done
printf '[OK] Train TOML files generated under config/generated/train\n'
