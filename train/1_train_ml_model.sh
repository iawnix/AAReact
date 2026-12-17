#!/usr/bin/env bash
set -euo pipefail

TRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${TRAIN_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
source "${PROJECT_ROOT}/config/scripts/common.sh"

# All workflow controls come from config/active_experiment.toml.
ACTIVE_CONFIG="${ACTIVE_CONFIG:-${PROJECT_ROOT}/config/active_experiment.toml}"
READER="${PROJECT_ROOT}/config/scripts/experiment_config.py"
mapfile -t TARGETS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field targets)
mapfile -t SEARCH_METHODS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field train_methods)
mapfile -t SEEDS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field seeds)
mapfile -t TEST_SIZES < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field test_sizes)
mapfile -t MODELS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field models)
mapfile -t DESCRIPTORS < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field descriptors)
HYPER_SPLIT_NAME="$(${PYTHON} "${READER}" --config "${ACTIVE_CONFIG}" --field reference_split)"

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

setup_logging() {
  RUN_ID="${RUN_ID:-$(date +%Y%m%d_%H%M%S)}"
  LOG_DIR="${LOG_DIR:-${LOG_ROOT}}"
  RUN_LOG="${RUN_LOG:-${LOG_DIR}/train_${RUN_ID}.log}"
  mkdir -p "$(dirname "${RUN_LOG}")"
  exec > >(tee -a "${RUN_LOG}") 2>&1
}

finish() {
  local status=$?
  if [ "${status}" -eq 0 ]; then
    ok "Train log saved: ${RUN_LOG}"
    ok "Extract metrics with: ${TRAIN_DIR}/2_extract_train_model_metric.sh ${RUN_LOG} ${ANALYSIS_ROOT}/train_metrics/training_metrics_${RUN_ID}.csv"
  else
    fail "Training workflow failed with status ${status}. Log saved: ${RUN_LOG}"
  fi
}

split_name_for() {
  local seed="$1"
  local test_size="$2"
  printf 'seed_%s_test_%s' "${seed}" "${test_size//./-}"
}

check_training_batches() {
  local batch_file="$1"
  "${PYTHON}" - "${batch_file}" <<'PY'
import pickle
import sys
from pathlib import Path

path = Path(sys.argv[1])
values = pickle.loads(path.read_bytes())
unique = sorted({float(value) for value in values})
if unique != [0]:
    raise SystemExit(f"Training data must contain only BATCH=0: {path} -> {unique}")
PY
}

setup_logging
trap finish EXIT

if [ "$#" -gt 0 ]; then
  fail "Edit config/active_experiment.toml to configure training."
  exit 2
fi

info "AAReact ML training workflow"
printf '  python: %s\n' "${PYTHON}"
printf '  targets: %s\n' "${TARGETS[*]}"
printf '  hyper_split: %s\n' "${HYPER_SPLIT_NAME}"
printf '  search_methods: %s\n' "${SEARCH_METHODS[*]}"
printf '  train_seeds: %s\n' "${SEEDS[*]}"
printf '  train_test_sizes: %s\n' "${TEST_SIZES[*]}"
printf '  models: %s\n' "${MODELS[*]}"
printf '  descriptors: %s\n' "${DESCRIPTORS[*]}"
printf '  config_root: %s\n' "${GENERATED_CONFIG_ROOT}/train"
printf '  active_config: %s\n' "${ACTIVE_CONFIG}"
printf '  log: %s\n' "${RUN_LOG}"

total_runs=0
for target in "${TARGETS[@]}"; do
  selected_or_all "${target}" "${TARGET_FILTER}" || continue
  case "${target}" in
    ddg|ee)
      ;;
    *)
      fail "Unsupported target in TARGETS: ${target}"
      exit 2
      ;;
  esac

  for search_method in "${SEARCH_METHODS[@]}"; do
    selected_or_all "${search_method}" "${SEARCH_FILTER}" || continue
    case "${search_method}" in
      grid|optuna)
        ;;
      *)
        fail "Unsupported search method in SEARCH_METHODS: ${search_method}"
        exit 2
        ;;
    esac

    for seed in "${SEEDS[@]}"; do
      if [[ -n "${SEED_FILTER}" && "${seed}" != "${SEED_FILTER}" ]]; then continue; fi
      for test_size in "${TEST_SIZES[@]}"; do
        train_split_name="$(split_name_for "${seed}" "${test_size}")"
        config_dir="${GENERATED_CONFIG_ROOT}/train/${target}/hyper_${HYPER_SPLIT_NAME}/search_${search_method}/${train_split_name}"

        if [ ! -d "${config_dir}" ]; then
          fail "Train config split does not exist: ${config_dir}"
          fail "Generate configs first with config/2_generate_train_tomls.sh."
          exit 1
        fi

        for model in "${MODELS[@]}"; do
          selected_or_all "${model}" "${MODEL_FILTER}" || continue
          for desc_type in "${DESCRIPTORS[@]}"; do
            selected_or_all "${desc_type}" "${DESCRIPTOR_FILTER}" || continue
            config_fp="${config_dir}/train_ml_${model}_${desc_type}.toml"
            if [ ! -f "${config_fp}" ]; then
              fail "Missing train config: ${config_fp}"
              exit 1
            fi
            check_training_batches "${DATASET_ROOT}/3_data_for_train/${target}/${train_split_name}/${desc_type}/train_test_data_batch.pkl"

            info "Train target=${target} hyper=${HYPER_SPLIT_NAME} search=${search_method} split=${train_split_name} model=${model} descriptor=${desc_type}"
            "${PYTHON}" "${PROJECT_ROOT}/src/AHO_train.py" \
              --task "train" \
              --model_config "${config_fp}" \
              --verbose True
            ok "Finished target=${target} search=${search_method} split=${train_split_name} model=${model} descriptor=${desc_type}"
            total_runs=$((total_runs + 1))
          done
        done
      done
    done
  done
done

if [[ "${total_runs}" -eq 0 ]]; then
  fail "No configured tasks matched the filters."
  exit 1
fi
ok "Finished ${total_runs} training runs."
