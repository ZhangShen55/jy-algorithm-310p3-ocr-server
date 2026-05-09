#!/usr/bin/env bash
set -euo pipefail

if [ "$#" -lt 1 ]; then
  echo "Usage: OCR_CONFIG=config.toml $0 npu0 [npu1 ...]"
  exit 1
fi

for inst in "$@"; do
  echo "starting ${inst}"
  OCR_INSTANCE="${inst}" nohup bash scripts/run_one.sh > "runtime/logs/${inst}.log" 2>&1 &
done

echo "started. logs: tail -f runtime/logs/<instance>.log"
