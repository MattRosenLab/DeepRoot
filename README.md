# DeepRoot

This is the public inference code for our manuscript:

**DeepRoot: Deep learning reveals 3D root architecture and environmental signatures in soil using low-field MRI**

DeepRoot applies pretrained super-resolution and segmentation models to 3D
plant-root MRI. For each input image, it saves:

1. The super-resolved image.
2. A segmentation of the raw input image.
3. A segmentation of the super-resolved image.

[Docker Hub](https://hub.docker.com/r/rosenlab/deeproot) ·
[Validation record](docs/VALIDATION.md)

## Run with Docker

Install Docker Desktop on an Apple Silicon Mac or Docker Engine on Ubuntu.
For Docker Desktop, set **Settings → Resources → Memory to 16 GB**.
The image supports ARM64 and AMD64 CPUs and includes both pretrained models
and a sorghum-root MRI example.

```bash
docker pull rosenlab/deeproot:0.1.0
docker run --rm rosenlab/deeproot:0.1.0 smoke-test --device cpu --output /tmp/smoke
```

Run the included example and save results on your computer:

```bash
mkdir -p outputs
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/outputs:/output" \
  rosenlab/deeproot:0.1.0 pipeline \
  --input /opt/deeproot/example_data --output /output/example --device cpu
```

To process your own images, place 3D, single-channel `.nii` or `.nii.gz` files
in an `input` folder:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/outputs:/output" \
  rosenlab/deeproot:0.1.0 pipeline \
  --input /input --output /output/my-run --device cpu
```

## Run natively on macOS or Ubuntu

Use Python 3.12. On Apple Silicon, use an ARM64 Python installation.

```bash
git clone https://github.com/hongweilibran/DeepRoot.git
cd DeepRoot
python3.12 -m venv .venv
source .venv/bin/activate
```

Install PyTorch on macOS:

```bash
python -m pip install torch==2.7.1
```

On Ubuntu, install the CPU build instead:

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

Install DeepRoot and copy the pretrained models from the Docker image:

```bash
python -m pip install -r requirements/inference.txt
python -m pip install --no-deps ./vendor/skeleton-recall .
bash scripts/get_models.sh
deeproot doctor --device cpu
deeproot smoke-test --device cpu --output outputs/smoke
```

Docker must be running for `get_models.sh`. The model weights are distributed
in the Docker image and excluded from Git. Once copied into `models/`, native
inference does not require Docker.

```bash
deeproot pipeline --input example_data --output outputs/example --device cpu
```

Replace `example_data` with a single NIfTI file or a folder of NIfTI files.

## Outputs and settings

```text
outputs/example/
  sr/<case>_0000.nii.gz       Super-resolved image
  segment_raw/<case>.nii.gz  Raw-input segmentation
  segment_sr/<case>.nii.gz   Super-resolved-image segmentation
  run.json                  Settings, versions, and model checksums
```

Both masks use **0 = background** and **1 = root**. Each mask is an independent
prediction aligned to its corresponding image. The supplied example is 128³ at
2 mm; its super-resolved image is 256³ at 1 mm. Both segmentation predictions
use the supplied **1 mm inference plans**.

- `--threads 4`: CPU thread count; default 4.
- `--tile-size 64`: reduce SR activation memory; default 96.
- `--disable-tta`: disable segmentation mirror augmentation for a faster run.
  This changes predictions; mirroring is enabled by default.
- `--overwrite`: replace existing outputs.
- `deeproot pipeline --help`: show all options.

Full-volume CPU inference can take tens of minutes or longer. Native macOS was
faster than the ARM64 Docker image in our smoke test. This release uses CPU on
Macs; the published Docker image is CPU-only. See the validation record for
measured timings and test coverage.

## Development

```bash
python -m pip install -r requirements/dev.txt
python -m pytest
```

Build the image after obtaining the models:

```bash
docker build -t deeproot:local .
```

Upstream attribution and licenses are listed in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).
