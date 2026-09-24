#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
output_dir="${1:-outputs/example}"
if [[ $# -gt 0 ]]; then shift; fi
python -m deeproot pipeline \
  --input example_data --output "$output_dir" --device cpu "$@"
