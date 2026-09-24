# Inference validation

Validation date: 24 September 2026.

## Published container

Docker Hub tags `rosenlab/deeproot:0.1.0` and `rosenlab/deeproot:latest`
identify the same multi-platform image, containing `linux/arm64` and `linux/amd64`:

```text
sha256:c03a26ade7c82d47a38294bb96681493128bc3589d8c8cd2d4880506d8ce3527
```

The published image was pulled from Docker Hub, and `doctor --device cpu`
verified both model checksums and network state dictionaries.
Anonymous access to both tags and the documented `scripts/get_models.sh`
download were verified; all four model-bundle file checksums matched.

## Tests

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

An actual Ubuntu hardware run and NVIDIA GPU inference have not been tested.
The AMD64 test above ran under emulation on this Mac. The full supplied example
has not been compared with original Ubuntu predictions or ground-truth masks.
The full-volume run above disabled mirror augmentation; the CLI default enables it.
