#!/usr/bin/env bash
set -euo pipefail

rm -rf dist_obf
mkdir -p dist_obf

pyarmor gen -O dist_obf app

cp run.py run_gateway.py config.toml requirements.txt pyproject.toml dist_obf/
cp -r scripts deploy dist_obf/
mkdir -p dist_obf/runtime/logs dist_obf/runtime/tmp

echo "dist_obf generated."
