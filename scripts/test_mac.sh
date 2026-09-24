#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
python -m deeproot doctor --device cpu
python -m deeproot smoke-test --device cpu --output "${1:-outputs/smoke-mac}"
