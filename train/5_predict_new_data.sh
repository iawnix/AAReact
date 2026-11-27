#!/usr/bin/env bash
set -euo pipefail

TRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${TRAIN_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
source "${PROJECT_ROOT}/config/scripts/common.sh"

# 主模型身份从总配置读取；不把单个试跑视为全模型比较结果。
TARGET="${TARGET:-$(field primary_target)}"
HYPER_SPLIT="${HYPER_SPLIT:-$(field reference_split)}"
SEARCH_METHOD="${SEARCH_METHOD:-$(field primary_method)}"
SPLIT="${SPLIT:-$(field primary_split)}"
MODEL_NAME="${MODEL_NAME:-$(field primary_model)}"
DESCRIPTOR="${DESCRIPTOR:-$(field primary_descriptor)}"
DATASET="${DATASET:-extra}"
SELECTION_SEED="${SELECTION_SEED:-1}"
SELECTION_TEST_SIZE="${SELECTION_TEST_SIZE:-0.2}"
SELECTION_RMSE_TEST="${SELECTION_RMSE_TEST:-not_recorded}"
SELECTION_MAE_TEST="${SELECTION_MAE_TEST:-not_recorded}"
SELECTION_R2_TEST="${SELECTION_R2_TEST:-not_recorded}"
SELECTION_SPEARMANR_TEST="${SELECTION_SPEARMANR_TEST:-not_recorded}"

MODEL_PATH="${MODEL_PATH:-${RUN_ROOT}/models/${TARGET}/hyper_${HYPER_SPLIT}/search_${SEARCH_METHOD}/${SPLIT}/${MODEL_NAME}_${DESCRIPTOR}.pkl}"
DATA_DIR="${DATA_DIR:-${DATASET_ROOT}/3_data_for_train/${TARGET}/${SPLIT}/${DESCRIPTOR}}"
OUTPUT="${OUTPUT:-${PREDICTION_ROOT}/extra_batch1/${TARGET}_hyper_${HYPER_SPLIT}_search_${SEARCH_METHOD}_split_${SPLIT}_${MODEL_NAME}_${DESCRIPTOR}_${DATASET}_predictions.csv}"
DATA_X="${DATA_X:-${DATA_DIR}/${DATASET}_data_x.npy}"

if [[ ! -f "${MODEL_PATH}" ]]; then
  printf '[FAIL] Model file does not exist: %s\n' "${MODEL_PATH}" >&2
  exit 1
fi
if [[ ! -d "${DATA_DIR}" ]]; then
  printf '[FAIL] Data directory does not exist: %s\n' "${DATA_DIR}" >&2
  exit 1
fi
if [[ ! -f "${DATA_X}" ]]; then
  printf '[FAIL] Feature matrix does not exist: %s\n' "${DATA_X}" >&2
  exit 1
fi
if [[ "${DATASET}" == "extra" ]]; then
  BATCH_FILE="${DATA_DIR}/${DATASET}_data_batch.pkl"
  if [[ ! -f "${BATCH_FILE}" ]]; then
    printf '[FAIL] Extra batch manifest does not exist: %s\n' "${BATCH_FILE}" >&2
    exit 1
  fi
  "${PYTHON}" - "${BATCH_FILE}" <<'PY'
import pickle
import sys
from pathlib import Path

path = Path(sys.argv[1])
values = pickle.loads(path.read_bytes())
unique = sorted({float(value) for value in values})
if unique != [1]:
    raise SystemExit(f"Extra prediction data must contain only BATCH=1: {path} -> {unique}")
PY
fi

printf '[INFO] AAReact prediction workflow\n'
printf '  python: %s\n' "${PYTHON}"
printf '  selected_by: seed=%s, test_size=%s\n' "${SELECTION_SEED}" "${SELECTION_TEST_SIZE}"
printf '  selected_metrics: RMSE_test=%s, MAE_test=%s, R2_test=%s, Spearmanr_test=%s\n' "${SELECTION_RMSE_TEST}" "${SELECTION_MAE_TEST}" "${SELECTION_R2_TEST}" "${SELECTION_SPEARMANR_TEST}"
printf '  target: %s\n' "${TARGET}"
printf '  hyper_split: %s\n' "${HYPER_SPLIT}"
printf '  search_method: %s\n' "${SEARCH_METHOD}"
printf '  split: %s\n' "${SPLIT}"
printf '  model: %s\n' "${MODEL_NAME}"
printf '  descriptor: %s\n' "${DESCRIPTOR}"
printf '  dataset: %s\n' "${DATASET}"
printf '  model_path: %s\n' "${MODEL_PATH}"
printf '  data_dir: %s\n' "${DATA_DIR}"
printf '  data_x: %s\n' "${DATA_X}"
printf '  output: %s\n' "${OUTPUT}"

cd "${PROJECT_ROOT}"
exec "${PYTHON}" "${TRAIN_DIR}/script/predict_new_data.py" \
  --target "${TARGET}" \
  --hyper-split "${HYPER_SPLIT}" \
  --search-method "${SEARCH_METHOD}" \
  --split "${SPLIT}" \
  --model-name "${MODEL_NAME}" \
  --descriptor "${DESCRIPTOR}" \
  --dataset "${DATASET}" \
  --model "${MODEL_PATH}" \
  --data-dir "${DATA_DIR}" \
  --data-x "${DATA_X}" \
  --output "${OUTPUT}" \
  "$@"
