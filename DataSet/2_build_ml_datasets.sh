#!/usr/bin/env bash
set -euo pipefail

DATASET_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${DATASET_ROOT}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
source "${PROJECT_ROOT}/config/scripts/common.sh"
ACTIVE_CONFIG="${ACTIVE_CONFIG:-${PROJECT_ROOT}/config/active_experiment.toml}"
READER="${PROJECT_ROOT}/config/scripts/experiment_config.py"
SOURCE_CSV="${SOURCE_CSV:-$(field source_csv)}"

mapfile -t TARGET_LIST < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field dataset_targets)
mapfile -t SEED_LIST < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field seeds)
mapfile -t TEST_SIZE_LIST < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field test_sizes)
mapfile -t TRAIN_BATCHES < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field train_batches)
mapfile -t EXTRA_BATCHES < <("${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field extra_batches)

for feature_csv in rdkit_desc xtb soap acsf; do
  test -s "${DATASET_ROOT}/2_raw_features/${feature_csv}_features.csv" || {
    echo "Missing raw feature file: ${DATASET_ROOT}/2_raw_features/${feature_csv}_features.csv" >&2
    echo "Run DataSet/1_build_raw_features.sh first." >&2
    exit 1
  }
done

for target in "${TARGET_LIST[@]}"; do
  for seed in "${SEED_LIST[@]}"; do
    for test_size in "${TEST_SIZE_LIST[@]}"; do
      echo "[INFO] Build target=${target} seed=${seed} test_size=${test_size} train_batches=${TRAIN_BATCHES[*]} extra_batches=${EXTRA_BATCHES[*]}"
      "${PYTHON}" "${PROJECT_ROOT}/DataSet/scripts/build_ml_dataset.py" \
        --base "${DATASET_ROOT}" \
        --source-csv "${SOURCE_CSV}" \
        --target "${target}" \
        --rdkit-k "$(field features_rdkit_k)" --soap-k "$(field features_soap_k)" --acsf-k "$(field features_acsf_k)" --zero-std-atol "$(field features_zero_std_atol)" \
        --seed "${seed}" \
        --test-size "${test_size}" \
        --train-batches "${TRAIN_BATCHES[@]}" \
        --extra-batches "${EXTRA_BATCHES[@]}"

      "${PYTHON}" "${PROJECT_ROOT}/DataSet/scripts/combine_ml_dataset.py" \
        --base "${DATASET_ROOT}" \
        --target "${target}" \
        --seed "${seed}" \
        --test-size "${test_size}"

      "${PYTHON}" "${PROJECT_ROOT}/DataSet/scripts/validate_ml_dataset.py" \
        --base "${DATASET_ROOT}" \
        --target "${target}" \
        --seed "${seed}" \
        --test-size "${test_size}" \
        --source-csv "${SOURCE_CSV}" >/dev/null
    done
  done
done

echo "[OK] Built and validated all configured target/split datasets."
