# syntax=docker/dockerfile:1
# CPU: linux/arm64 (Apple Silicon Docker) and linux/amd64 (Ubuntu).
# For NVIDIA Ubuntu: --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu126
FROM python:3.12-slim-bookworm AS runtime
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu
LABEL org.opencontainers.image.title="DeepRoot" \
    org.opencontainers.image.description="Pretrained 3D plant-root MRI super-resolution and segmentation inference" \
    org.opencontainers.image.version="0.1.0" \
    org.opencontainers.image.source="https://github.com/hongweilibran/DeepRoot" \
    org.opencontainers.image.url="https://hub.docker.com/r/rosenlab/deeproot"
ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    DEEPROOT_MODELS=/opt/deeproot/models \
    MPLCONFIGDIR=/tmp/matplotlib \
    nnUNet_compile=false
WORKDIR /opt/deeproot
RUN apt-get update && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*
COPY requirements/inference.txt requirements/inference.txt
RUN python -m pip install torch==2.7.1 --index-url ${TORCH_INDEX_URL} \
    && python -m pip install -r requirements/inference.txt
COPY vendor/skeleton-recall vendor/skeleton-recall
COPY pyproject.toml README.md ./
COPY deeproot deeproot
RUN python -m pip install --no-deps ./vendor/skeleton-recall . \
    && python -m pip check \
    && python -c "from deeproot.segment import load_predictor; from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor"
COPY THIRD_PARTY_NOTICES.md ./
RUN mkdir -p /output /opt/deeproot/models && chmod 1777 /output
USER 10001:10001
ENTRYPOINT ["deeproot"]
CMD ["--help"]

# Default image includes the pretrained model bundle and a sorghum-root example.
# --target runtime builds a smaller image for externally mounted model bundles.
FROM runtime AS inference
COPY models/ /opt/deeproot/models/
COPY example_data/ /opt/deeproot/example_data/
RUN deeproot doctor --device cpu
