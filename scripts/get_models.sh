#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
image=rosenlab/deeproot:0.1.0
docker pull "$image"
container=$(docker create "$image")
trap 'docker rm "$container" >/dev/null' EXIT
mkdir -p models
docker cp "$container:/opt/deeproot/models/." models/
echo 'Pretrained models are ready in models/.'
