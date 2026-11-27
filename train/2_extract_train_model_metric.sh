#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
PYTHON="${PYTHON:-/home/iaw/soft/conda/2024.06.1/envs/python3.12/bin/python}"
source "${PROJECT_ROOT}/config/scripts/common.sh"
train_log="${1:-}"
if [[ -z "${train_log}" ]]; then
  train_log="$("${PYTHON}" - "${LOG_ROOT}" <<'PYC'
from pathlib import Path
import sys
paths = list(Path(sys.argv[1]).glob("train_*.log"))
if not paths:
    raise SystemExit("No training log available")
print(max(paths, key=lambda p: p.stat().st_mtime))
PYC
)"
fi
train_metric="${2:-${ANALYSIS_ROOT}/train_metrics/training_metrics.csv}"

if [ ! -f "${train_log}" ]; then
  printf '[FAIL] Train log does not exist: %s\n' "${train_log}" >&2
  exit 1
fi

mkdir -p "$(dirname "${train_metric}")"

printf '%s\n' \
  "target,hyper_split,search_method,split,seed,test_size,model,descriptor,R2_train,R2_test,R_train,R_test,Spearmanr_train,Spearmanr_test,MSE_train,MSE_test,MAE_train,MAE_test,RMSE_train,RMSE_test" \
  > "${train_metric}"

awk '
function reset_context() {
    target = "";
    hyper = "";
    search_method = "";
    split_name = "";
    seed = "";
    test_size = "";
    model = "";
    desc = "";
}

function update_split_fields(n, parts) {
    seed = "";
    test_size = "";
    if (split_name == "") {
        return;
    }
    n = split(split_name, parts, "_");
    if (n >= 4 && parts[1] == "seed" && parts[3] == "test") {
        seed = parts[2];
        test_size = parts[4];
        gsub(/-/, ".", test_size);
    }
}

BEGIN {
    reset_context();
}

/^\[INFO\] Train / {
    reset_context();
    for (i = 1; i <= NF; i++) {
        split($i, kv, "=");
        if (kv[1] == "target") {
            target = kv[2];
        } else if (kv[1] == "hyper") {
            hyper = kv[2];
        } else if (kv[1] == "search") {
            search_method = kv[2];
        } else if (kv[1] == "split") {
            split_name = kv[2];
        } else if (kv[1] == "model") {
            model = kv[2];
        } else if (kv[1] == "descriptor") {
            desc = kv[2];
        }
    }
    update_split_fields();
    next;
}

/^Train: model/ {
    reset_context();
    split($2, model_part, /\[|\]/);
    split($3, desc_part, /\[|\]/);
    model = model_part[2];
    desc = desc_part[2];
    next;
}

/^Info\[iaw\]:> Result/ {
    line = $0;
    sub(/^Info\[iaw\]:> Result, /, "", line);
    gsub(/, /, ",", line);
    print target "," hyper "," search_method "," split_name "," seed "," test_size "," model "," desc "," line;
}
' "${train_log}" >> "${train_metric}"

row_count="$(($(wc -l < "${train_metric}") - 1))"
printf '[OK] Extracted %s rows to %s\n' "${row_count}" "${train_metric}"
