#!/usr/bin/env bash
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ASCEND_WORK_PATH="${ASCEND_WORK_PATH:-$REPO_ROOT/runtime/ascend_work}"
export MS_COMPILER_CACHE_PATH="${MS_COMPILER_CACHE_PATH:-$REPO_ROOT/runtime/ms_compiler_cache}"
mkdir -p "$ASCEND_WORK_PATH" "$MS_COMPILER_CACHE_PATH"

MINDOCR_ROOT="${MINDOCR_ROOT:-/root/workspaces/zhangs/mindocr}"
export PYTHONPATH="${MINDOCR_ROOT}/tools/infer/text/utils:${MINDOCR_ROOT}/tools/infer/text:${MINDOCR_ROOT}:${PYTHONPATH:-}"

python run.py
