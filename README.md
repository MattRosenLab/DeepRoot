# DeepRoot

This is the public code for our manuscript:

**DeepRoot: Deep learning reveals 3D root architecture and environmental signatures in soil using low-field MRI**

DeepRoot applies pretrained super-resolution and segmentation models to 3D
plant-root MRI. For each input image, it saves:

1. The super-resolved image.
2. A segmentation of the raw input image.
3. A segmentation of the super-resolved image.
4. Root-trait CSVs for both segmentation masks.

[Docker Hub](https://hub.docker.com/r/rosenlab/deeproot) ·
[Validation record](docs/VALIDATION.md) · [Trait definitions](docs/TRAITS.md)

## Run with Docker

Install Docker Desktop on an Apple Silicon Mac or Docker Engine on Ubuntu.
For Docker Desktop, set **Settings → Resources → Memory to 16 GB**.
The image supports ARM64 and AMD64 CPUs and includes both pretrained models.
Place your own 3D NIfTI images in an `input` folder. No example MRI is bundled;
the smoke test creates a small synthetic image.

```bash
docker pull rosenlab/deeproot:0.2.0
docker run --rm rosenlab/deeproot:0.2.0 smoke-test --device cpu --output /tmp/smoke
```

To process your own images, place 3D, single-channel `.nii` or `.nii.gz` files
in an `input` folder:

```bash
mkdir -p outputs
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/outputs:/output" \
  rosenlab/deeproot:0.2.0 pipeline \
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

Install DeepRoot and download the pretrained models from the GitHub release:

```bash
python -m pip install -r requirements/inference.txt
python -m pip install --no-deps ./vendor/skeleton-recall .
python scripts/download_models.py
deeproot doctor --device cpu
deeproot smoke-test --device cpu --output outputs/smoke
```

This Python workflow does **not** require Docker. The download script verifies
the model archive and individual model files. Weights are stored in `models/`
and excluded from Git; they are also included in the Docker image.

Run the complete pipeline as a Python script, with one input folder and one
output folder:

```bash
python run_inference.py --input input --output outputs/my-run --device cpu
```

Place your 3D NIfTI images in `input`, or replace `input` with your image folder. All `.nii` and
`.nii.gz` files directly inside that folder are processed; subfolders are not
searched. A single NIfTI file is also accepted. The equivalent installed command
is `deeproot pipeline --input input --output outputs/my-run --device cpu`.

## Outputs and settings

```text
outputs/my-run/
  sr/<case>_0000.nii.gz       Super-resolved image
  segment_raw/<case>.nii.gz  Raw-input segmentation
  segment_sr/<case>.nii.gz   Super-resolved-image segmentation
  statistics/case_level_metrics.csv    One summary row per mask
  statistics/branch_level_metrics.csv  One row per retained branch
  run.json                  Settings, versions, and model checksums
```

Both masks use **0 = background** and **1 = root**. Each mask is an independent
prediction aligned to its corresponding image. The SR target defaults to 1 in the input header's spatial units (1 mm for mm headers). Both segmentation predictions
use the supplied **1 mm inference plans**.

The summary CSV has two rows per image: `segmentation=raw` and `segmentation=sr`.
It reports root volume, retained branch count and length, thickness, and flush
angle. Column names state the physical units: mm, mm³, or degrees.

Trait extraction follows the supplied `root_thickness_flush_angle_v3.1.py` method.
By default it analyzes the largest 6-connected component with holes filled;
`--no-lcc` analyzes all original foreground voxels. Saved segmentation masks are
unchanged. The default growth direction starts at **low indices along input
voxel axis 2**. Set `--top-axis` and `--top-is-high` to match your acquisition.
The pipeline preserves this physical direction when SR reorients the image.
See [trait definitions and limitations](docs/TRAITS.md) before comparing measurements.

To compute CSVs from existing binary masks without rerunning SR or segmentation:

```bash
deeproot traits --input path/to/masks --output outputs/traits --segmentation-name raw
```

- `--threads 4`: CPU thread count; default 4.
- `--tile-size 64`: reduce SR activation memory; default 96.
- `--disable-tta`: disable segmentation mirror augmentation for a faster run.
  This changes predictions; mirroring is enabled by default.
- `--overwrite`: replace existing outputs.
- `--assume-mm`: explicitly treat unknown NIfTI spatial units as mm for traits.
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
