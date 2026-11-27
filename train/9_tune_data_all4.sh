#!/usr/bin/env bash
set -euo pipefail
TRAIN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${TRAIN_DIR}/.mplconfig}"
mkdir -p "${MPLCONFIGDIR}"
exec "${PYTHON}" -u "${TRAIN_DIR}/script/tune_data_all4.py" "$@"
