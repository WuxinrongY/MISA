#!/usr/bin/env bash
set -euo pipefail

# The script is location-independent: it can be launched from any directory.
SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# Override any value from the shell, for example:
# DATA_YAML=/data/IRDST/dataset.yaml DEVICE=1 GAP=2 bash train.sh
DATASET_NAME="${DATASET_NAME:-IRDST}"
DATA_YAML="${DATA_YAML:-${SCRIPT_DIR}/datasets/${DATASET_NAME}/dataset.yaml}"
DEVICE="${DEVICE:-0}"
GAP="${GAP:-1}"
MASK_DIRNAME="${MASK_DIRNAME:-masks}"
PROJECT_DIR="${PROJECT_DIR:-${SCRIPT_DIR}/runs/${DATASET_NAME}}"
RUN_VALIDATION="${RUN_VALIDATION:-1}"

MODELS=("MISA-r18" "MISA-YOLO11")
export MISA_MASK_DIRNAME="${MASK_DIRNAME}"

if [[ ! -f "${DATA_YAML}" ]]; then
    echo "Dataset YAML not found: ${DATA_YAML}" >&2
    echo "Set DATA_YAML=/absolute/path/to/dataset.yaml before running this script." >&2
    exit 2
fi

for model_name in "${MODELS[@]}"; do
    model_yaml="${SCRIPT_DIR}/models/${model_name}.yaml"
    run_name="${DATASET_NAME}_${model_name}-GAP${GAP}"

    if [[ ! -f "${model_yaml}" ]]; then
        echo "Model YAML not found: ${model_yaml}" >&2
        exit 2
    fi

    echo "Training ${run_name}"
    python "${SCRIPT_DIR}/tools.py" --mode train \
        --path_yaml "${model_yaml}" \
        --data_path "${DATA_YAML}" \
        --device "${DEVICE}" \
        --project "${PROJECT_DIR}" \
        --name "${run_name}" \
        --init_weight ""

    if [[ "${RUN_VALIDATION}" == "1" ]]; then
        best_weight="${PROJECT_DIR}/${run_name}/weights/best.pt"
        if [[ ! -f "${best_weight}" ]]; then
            echo "Training completed but best weight was not found: ${best_weight}" >&2
            exit 3
        fi

        echo "Validating ${run_name}"
        python "${SCRIPT_DIR}/tools.py" --mode val \
            --init_weight "${best_weight}" \
            --data_path "${DATA_YAML}" \
            --device "${DEVICE}" \
            --project "${PROJECT_DIR}" \
            --name "${run_name}"
    fi
done
