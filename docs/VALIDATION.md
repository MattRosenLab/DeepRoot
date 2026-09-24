# Inference validation

Validation date: 24 September 2026.

## Version 0.2.0: traits and native Python script

- 32 regression tests pass, including physical lengths/diameters/angles, anisotropic
  distances, spatial units, first-slice paths, component filtering, empty masks,
  direction preservation across axis flips/permutations, and multi-image folders.
- The refined tracer matches the supplied script on a branched anisotropic fixture
  in both growth directions, apart from the separately tested intentional fixes.
- `python run_inference.py` processed two synthetic input images with the actual
  pretrained models in 28.79 seconds on the Mac CPU. It wrote six images, four
  case-level rows, and branch statistics. One case's three image arrays are
  bit-for-bit identical to the corresponding v0.1.0 native smoke-test outputs.
- The standalone trait command processed both saved full-size example masks.
  With default filtering, it retained 61 raw-mask branches and 91 SR-mask branches.
  The whole unmodified mask volumes were 126,504 mm³ and 103,770 mm³; after the
  largest-component/hole-filling step, analyzed volumes were 80,760 mm³ and
  68,684 mm³. These are method outputs, not biological accuracy measurements.
- The Python model installer verified the 129,391,851-byte release archive and
  all extracted model files in an empty directory, without Docker.
- Real-weight container smoke tests passed on ARM64 (247.86 seconds) and AMD64
  under Mac emulation (34.81 seconds). Both produced all images and CSVs.
  The CSV values matched native results within 0.000002 in the recorded units;
  all three image arrays were unchanged from v0.1.0 on each respective platform.
  Measurements are recorded in `traits-validation.json`. These single-case
  container times are not directly comparable with the two-case Python time.

The model weights and inference calculations are unchanged. This release adds
the documented trait method after segmentation. Full-volume segmentation was
not rerun for the trait-only check; it used the validated masks recorded below.
Version 0.2.0 excludes the example MRI, matching its removal from GitHub. The
synthetic smoke test remains available. The original validation image is retained
locally outside the public repository.

## Original version 0.1.0 container

Docker Hub tag `rosenlab/deeproot:0.1.0` identifies the original multi-platform
image, containing `linux/arm64` and `linux/amd64`:

```text
sha256:c03a26ade7c82d47a38294bb96681493128bc3589d8c8cd2d4880506d8ce3527
```

The published image was pulled from Docker Hub, and `doctor --device cpu`
verified both model checksums and network state dictionaries.
Anonymous access and the original Docker-based model download were verified;
all four model-bundle file checksums matched. Since v0.2.0, the native model
installer downloads directly from GitHub instead.

## Version 0.1.0 tests

- 14 regression tests passed after the inference-only folder cleanup.
- The relocated SR network and spatial functions are AST-identical to the supplied
  implementation; the cleanup does not change their calculations.
- Both pretrained networks pass checksum verification and strict weight loading.
- The bundled nnU-Net runtime contains the 40 Python modules required for inference.
- Native macOS and both Linux container architectures produce all three outputs.

## Platform comparison

The pretrained smoke test used the same synthetic 16³ image at 2 mm,
producing a 32³ super-resolved image at 1 mm and two independent masks. All runs
used four CPU threads with segmentation mirroring disabled.

| Environment | Pipeline time |
|---|---:|
| Native macOS ARM64 | 20.72 seconds |
| Linux ARM64 container on the Mac | 257.53 seconds |
| Linux AMD64 container under Mac emulation | 34.96 seconds |

All output shapes and affines matched across environments. Both masks were
voxel-for-voxel identical: 325 foreground voxels in the raw-input mask and 1,360
in the SR-image mask. Maximum absolute SR differences relative to native macOS
were 0.0001220703125 (ARM64 Linux) and 0.000152587890625 (AMD64 Linux).

These are small-case execution checks, not segmentation accuracy measurements
or full-volume performance estimates. Native macOS is faster than the ARM64
container for this case. Measurements are recorded in `container-validation.json`;
package snapshots are in the `environment-*.txt` files.

The host is an Apple Silicon Mac with 128 GiB RAM and 18 CPU cores. Docker Desktop
4.92.0 and Engine 29.8.0 run the Linux containers. The release checks used a
**16 GiB Docker VM**. The outputs were also confirmed identical to the
corresponding outputs before the folder cleanup.

## Supplied sorghum-root example

The full supplied 128³/2 mm plant-root MRI was processed on the Mac CPU with
`--threads 8 --tile-size 128 --disable-tta`. Pipeline time was **1202.51 seconds**
(20.04 minutes).

| Output | Shape | Spacing | Foreground voxels |
|---|---|---|---:|
| Super-resolved image | 256³ | 1 mm | — |
| Raw-input mask | 128³ | 2 mm | 15,813 |
| Super-resolved-image mask | 256³ | 1 mm | 103,770 |

The SR image is finite. Each binary uint8 mask matches its corresponding image's
shape and affine. The raw input was unchanged. Both segmentation runs use the
author-confirmed 1 mm inference plans. Model hashes and provenance are recorded
in `models/manifest.json`. Local outputs and logs are kept outside the public
repository in the sibling `DeepRoot-local/` folder.

## Remaining validation

GitHub Actions passed the v0.1.0 synthetic-network regression tests on macOS 14,
Ubuntu 22.04 AMD64, and Ubuntu 24.04 ARM64, and built both Linux container runtimes.
Actual pretrained-model inference on an Ubuntu host and NVIDIA GPU inference have not been tested.
The AMD64 test above ran under emulation on this Mac. The full supplied example
has not been compared with original Ubuntu predictions or ground-truth masks.
The full-volume run above disabled mirror augmentation; the CLI default enables it.
