# DeepRoot

DeepRoot maps **3D root architecture in intact soil cores** using low-field MRI.
It segments each scan before and after super-resolution (SR) and measures root
volume, branch count, length, thickness and angle in both masks.

[Docker quickstart](#run-with-docker) · [Python setup](#run-with-python) ·
[Pretrained models](https://github.com/hongweilibran/DeepRoot/releases/tag/v0.2.0) ·
[Trait definitions](docs/TRAITS.md) · [Validation](docs/VALIDATION.md)

[![Rotating 3D masks of sorghum roots in clay (top) and silt loam (bottom) at 60, 85, 100 and 120 days after planting. The scale bar represents 5 cm.](docs/media/root-preview.webp)](docs/media/deeproot.mp4?raw=true)

**[Full video (36 s, MP4)](docs/media/deeproot.mp4?raw=true)** ·
0:00 Soil texture · 0:12 Water availability · 0:24 Native vs. SR segmentation

The preview shows different sorghum plants at four dates after planting.
Day 60 was rainfed. Days 85, 100 and 120 show plants from water-deficit plots,
with day 85 sampled before the soil dried down. The video also compares both
watering treatments in silt loam on days 100 and 120.

## From MRI to root traits

[![Figure 1. Low-field MRI of intact soil cores, reference measurements at harvest, training of the two models, and extraction of root traits for comparisons across soil and moisture conditions.](docs/media/figure-1.png)](docs/media/figure-1.png)

**Figure 1.** We scanned intact soil cores and measured the roots at harvest
(A–B). DeepRoot combines super-resolution and topology-aware segmentation
(C) to trace branches and compare root architecture across environments (D).

*Hongwei Bran Li et al. DeepRoot: Deep learning reveals 3D root architecture and environmental signatures in soil using low-field MRI.*

## Run with Docker

The [Docker image](https://hub.docker.com/r/rosenlab/deeproot) includes both
pretrained models and runs on ARM64 and AMD64 CPUs. Use Docker Desktop on
Apple Silicon or Docker Engine on Ubuntu. In Docker Desktop, set **Settings →
Resources → Memory** to **16 GB**.

### Test the installation

The smoke test generates a small synthetic scan and checks the images, masks
and trait tables. Look for `Smoke test PASSED` in the terminal. Docker removes
the temporary test files when the container exits.

```bash
docker pull rosenlab/deeproot:0.2.0
docker run --rm rosenlab/deeproot:0.2.0 smoke-test --device cpu --output /tmp/smoke
```

### Process your scans

Create two folders in your working directory.

```bash
mkdir -p input outputs
```

Place single-channel 3D NIfTI files (`.nii` or `.nii.gz`) directly in
`input/`. DeepRoot reads only the top level. Each filename must be unique
after removing the extension and any trailing `_0000`.

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/outputs:/output" \
  rosenlab/deeproot:0.2.0 pipeline \
  --input /input --output /output/my-run --device cpu
```

For one scan, replace `--input /input` with a file path such as
`--input /input/plant01.nii.gz`. A full volume can take tens of minutes on a
CPU. See the [measured runtimes](docs/VALIDATION.md) and [output files](#outputs).

## Run with Python

Use Python 3.12 on macOS or Ubuntu. On Apple Silicon, use ARM64 Python.
The native installation runs independently of Docker.

```bash
git clone https://github.com/hongweilibran/DeepRoot.git
cd DeepRoot
python3.12 -m venv .venv
source .venv/bin/activate
```

Install PyTorch for your platform.

**macOS**

```bash
python -m pip install torch==2.7.1
```

**Ubuntu (CPU)**

```bash
python -m pip install torch==2.7.1 --index-url https://download.pytorch.org/whl/cpu
```

Install the inference package from the repository root.

```bash
python -m pip install -r requirements/inference.txt
python -m pip install --no-deps ./vendor/skeleton-recall .
```

If you already have binary masks, you can [measure traits](#measure-existing-masks)
now. For MRI inference, download the pretrained models and check the installation.
The installer verifies the archive (about 129 MB) and the files in `models/`.

```bash
python scripts/download_models.py
deeproot doctor --device cpu
deeproot smoke-test --device cpu --output outputs/smoke
```

Replace `input` with a NIfTI file or a folder of scans.

```bash
python run_inference.py --input input --output outputs/my-run --device cpu
```

The equivalent CLI command is
`deeproot pipeline --input input --output outputs/my-run --device cpu`.
Run it from the repository root or set `DEEPROOT_MODELS` to the model directory.

## Outputs

For an input named `plant01.nii.gz`, look in `outputs/my-run/` for these files.

| File | Contents |
| --- | --- |
| `sr/plant01_0000.nii.gz` | Super-resolved MRI |
| `segment_raw/plant01.nii.gz` | Root mask on the native scan grid |
| `segment_sr/plant01.nii.gz` | Root mask on the SR grid |
| `statistics/case_level_metrics.csv` | Two rows per scan, labeled `raw` and `sr` |
| `statistics/branch_level_metrics.csv` | One row per retained branch |
| `run.json` | Settings, software versions and model checksums |

Both masks encode **0 for background** and **1 for root**. Each prediction
aligns with its own image. Both use the supplied 1 mm inference plans.
The default SR target spacing is one unit in the NIfTI header (1 mm for
scans with millimeter units).

Trait tables report lengths and thicknesses in mm, volumes in mm³ and angles
in degrees. Branch IDs are local to each mask. To compare the two predictions,
start with the case-level rows for the same scan.

### Measure existing masks

With the Python package installed, run the following command on 3D binary
NIfTI masks. This step works without model weights.

```bash
deeproot traits --input path/to/masks --output outputs/traits --segmentation-name raw
```

**Check the root orientation before measuring angles.** By default, DeepRoot
expects the root crown at low indices along voxel axis 2. Use `--top-axis`
and `--top-is-high` to match your scan. The full pipeline carries this physical
direction into the SR image. For standalone masks, use the axes of the supplied
mask.

By default, trait analysis keeps the largest 6-connected component and fills
enclosed holes. Use `--no-lcc` to measure the original foreground. Filtering
affects only trait calculations. See [trait definitions and limitations](docs/TRAITS.md).

### Pipeline options

| Option | When to use it |
| --- | --- |
| `--threads 4` | Set the CPU thread count. The default is 4. |
| `--tile-size 64` | Reduce SR memory use with smaller tiles. The default edge length is 96 voxels. |
| `--disable-tta` | Skip mirror augmentation to speed up segmentation. This changes predictions. |
| `--assume-mm` | Treat unknown spatial units as millimeters when you have verified the spacing. |
| `--overwrite` | Replace existing outputs when rerunning a case. |

Run `deeproot pipeline --help` for all options.

## Development

After installing the Python package, run the regression tests.

```bash
python -m pip install -r requirements/dev.txt
python -m pytest
```

Build the Docker image after downloading the model weights.

```bash
docker build -t deeproot:local .
```

[Validation record](docs/VALIDATION.md) · [Third-party notices](THIRD_PARTY_NOTICES.md)
