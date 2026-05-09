#!/usr/bin/env bash
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh

MINDOCR_ROOT="${MINDOCR_ROOT:-/root/workspaces/zhangs/mindocr}"
export PYTHONPATH="${MINDOCR_ROOT}/tools/infer/text/utils:${MINDOCR_ROOT}/tools/infer/text:${MINDOCR_ROOT}:${PYTHONPATH:-}"

python run.py
