#!/usr/bin/env bash
set -euo pipefail

TRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${TRAIN_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
source "${PROJECT_ROOT}/config/scripts/common.sh"
ACTIVE_CONFIG="${ACTIVE_CONFIG:-${PROJECT_ROOT}/config/active_experiment.toml}"
READER="${PROJECT_ROOT}/config/scripts/experiment_config.py"
AHO_TRAIN="${PROJECT_ROOT}/src/AHO_train.py"

mapfile -t TARGETS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field targets)
HYPER_SPLIT_NAME="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field reference_split)"
mapfile -t SEARCH_METHODS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field hyper_methods)
mapfile -t MODELS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field models)
mapfile -t DESCRIPTORS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field descriptors)

# Optional filters resume one model or descriptor without changing the shared config.
TARGET_FILTER="${TARGET_FILTER:-}"
SEARCH_FILTER="${SEARCH_FILTER:-}"
MODEL_FILTER="${MODEL_FILTER:-}"
DESCRIPTOR_FILTER="${DESCRIPTOR_FILTER:-}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TRAIN_DIR}/.mplconfig}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${TRAIN_DIR}/.cache}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"

selected_or_all() {
  local value="$1"
  local filter="$2"
  [[ -z "${filter}" || "${value}" == "${filter}" ]]
}

if [[ "$#" -gt 0 ]]; then
  printf '[FAIL] This script reads config/active_experiment.toml and accepts no positional arguments.\n' >&2
  exit 2
fi

mkdir -p "${RUN_ROOT}/hyper/${HYPER_SPLIT_NAME}"
printf '[INFO] AAReact hyperparameter workflow\n'
printf '  reference split: %s\n' "${HYPER_SPLIT_NAME}"
printf '  targets: %s\n' "${TARGETS[*]}"
printf '  methods: %s\n' "${SEARCH_METHODS[*]}"
printf '  models: %s\n' "${MODELS[*]}"
printf '  descriptors: %s\n' "${DESCRIPTORS[*]}"

total_runs=0
for target in "${TARGETS[@]}"; do
  selected_or_all "${target}" "${TARGET_FILTER}" || continue
  for search_method in "${SEARCH_METHODS[@]}"; do
    selected_or_all "${search_method}" "${SEARCH_FILTER}" || continue
    config_dir="${GENERATED_CONFIG_ROOT}/hyper/${target}/${HYPER_SPLIT_NAME}/${search_method}"
    if [[ ! -d "${config_dir}" ]]; then
      printf '[FAIL] Missing hyper config directory: %s\n' "${config_dir}" >&2
      printf '[FAIL] Run config/1_generate_hyper_tomls.sh first.\n' >&2
      exit 1
    fi
    for model in "${MODELS[@]}"; do
      selected_or_all "${model}" "${MODEL_FILTER}" || continue
      for descriptor in "${DESCRIPTORS[@]}"; do
        selected_or_all "${descriptor}" "${DESCRIPTOR_FILTER}" || continue
        config_fp="${config_dir}/hyper_ml_${model}_${descriptor}.toml"
        if [[ ! -s "${config_fp}" ]]; then
          printf '[FAIL] Missing hyper config: %s\n' "${config_fp}" >&2
          exit 1
        fi
        printf '[INFO] hyper target=%s split=%s method=%s model=%s descriptor=%s\n' \
          "${target}" "${HYPER_SPLIT_NAME}" "${search_method}" "${model}" "${descriptor}"
        "${PYTHON}" "${AHO_TRAIN}" --task hyper --model_config "${config_fp}"
        total_runs=$((total_runs + 1))
      done
    done
  done
done

if [[ "${total_runs}" -eq 0 ]]; then
  fail "No configured tasks matched the filters."
  exit 1
fi
printf '[OK] Completed %s hyperparameter runs.\n' "${total_runs}"
