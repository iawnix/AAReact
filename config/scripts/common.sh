#!/usr/bin/env bash
ACTIVE_CONFIG="${ACTIVE_CONFIG:-${PROJECT_ROOT}/config/active_experiment.toml}"
READER="${PROJECT_ROOT}/config/scripts/experiment_config.py"
"${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field reference_split >/dev/null
field() { "${PYTHON}" "${READER}" --config "${ACTIVE_CONFIG}" --field "$1"; }
GENERATED_CONFIG_ROOT="$(field generated_config_root)"
RUN_ROOT="$(field run_root)"
ANALYSIS_ROOT="$(field analysis_root)"
PREDICTION_ROOT="$(field prediction_root)"
LOG_ROOT="$(field log_root)"
DATASET_ROOT="$(field dataset_root)"
export MPLCONFIGDIR="${MPLCONFIGDIR:-${PROJECT_ROOT}/train/.cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-${PROJECT_ROOT}/train/.cache}"
mkdir -p "${MPLCONFIGDIR}" "${XDG_CACHE_HOME}"
info() { printf '[INFO] %s\n' "$*"; }
ok() { printf '[OK] %s\n' "$*"; }
fail() { printf '[FAIL] %s\n' "$*" >&2; }
