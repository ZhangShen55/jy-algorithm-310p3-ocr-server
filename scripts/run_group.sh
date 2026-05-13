#!/usr/bin/env bash
set -euo pipefail

source /usr/local/Ascend/ascend-toolkit/set_env.sh

GROUP="${OCR_GROUP:-${1:-}}"
if [ -z "${GROUP}" ]; then
  echo "Usage: OCR_CONFIG=config.toml $0 npu0"
  exit 1
fi
export OCR_GROUP="${GROUP}"

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MINDOCR_ROOT="${MINDOCR_ROOT:-$REPO_ROOT/app/mindocr}"
export PYTHONPATH="${MINDOCR_ROOT}/tools/infer/text/utils:${MINDOCR_ROOT}/tools/infer/text:${MINDOCR_ROOT}:${PYTHONPATH:-}"

mkdir -p runtime/logs

worker_pids=()
worker_names=()
worker_ports=()
cleanup() {
  if [ "${#worker_pids[@]}" -gt 0 ]; then
    kill "${worker_pids[@]}" >/dev/null 2>&1 || true
  fi
}
trap cleanup EXIT

wait_worker() {
  local name="$1"
  local port="$2"
  for _ in $(seq 1 120); do
    if python - "${port}" <<'PY' >/dev/null 2>&1
import sys
import urllib.request

port = sys.argv[1]
with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=1) as resp:
    raise SystemExit(0 if resp.status == 200 else 1)
PY
    then
      echo "worker ${name} ready"
      return 0
    fi
    sleep 1
  done
  echo "worker ${name} failed to become ready on port ${port}"
  return 1
}

while read -r name device_id port; do
  echo "starting worker ${name} device_id=${device_id} port=${port}"
  OCR_INSTANCE="${name}" OCR_DEVICE_ID="${device_id}" OCR_PORT="${port}" bash scripts/run_one.sh > "runtime/logs/${name}.log" 2>&1 &
  worker_pids+=("$!")
  worker_names+=("${name}")
  worker_ports+=("${port}")
done < <(
  python - <<'PY'
from app.core.config import load_group_settings

settings = load_group_settings()
for worker in settings.workers:
    print(worker.name, worker.device_id, worker.port)
PY
)

for idx in "${!worker_names[@]}"; do
  wait_worker "${worker_names[$idx]}" "${worker_ports[$idx]}"
done

echo "starting gateway group=${GROUP}"
python run_gateway.py
