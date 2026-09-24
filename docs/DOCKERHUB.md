# DeepRoot

Public inference code for **DeepRoot: Deep learning reveals 3D root architecture
and environmental signatures in soil using low-field MRI**.

Super-resolution and root segmentation for low-field 3D plant MRI, with pretrained
models included. Supply a folder of your own 3D NIfTI images. One command produces:

1. A super-resolved image.
2. A segmentation of the raw input image.
3. A segmentation of the super-resolved image.
4. CSV statistics for both segmentation masks.

Source and full documentation: [hongweilibran/DeepRoot](https://github.com/hongweilibran/DeepRoot).

## Install and check

Install Docker Desktop on an Apple Silicon Mac, or Docker Engine on Ubuntu.
Set Docker Desktop memory to **16 GB** under Settings → Resources.
The CPU image supports `linux/arm64` and `linux/amd64`; Docker selects your
architecture automatically. The image uses CPU inference, including on Macs.

```bash
docker pull rosenlab/deeproot:0.2.0
docker run --rm rosenlab/deeproot:0.2.0 doctor --device cpu
docker run --rm rosenlab/deeproot:0.2.0 smoke-test --device cpu --output /tmp/smoke
```

The smoke test uses the pretrained models on a small synthetic image and checks
all three images and the trait CSVs. Its temporary results are deleted when the container exits.

## Run an image folder

Place 3D, single-channel `.nii` or `.nii.gz` images in an `input` folder:

```bash
mkdir -p outputs
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/input:/input:ro" -v "$PWD/outputs:/output" \
  rosenlab/deeproot:0.2.0 pipeline \
  --input /input --output /output/my-run --device cpu
```

For a single image, use `--input /input/your_image.nii.gz`. The image does not
bundle example MRI data; the smoke test generates a synthetic image. Full-volume
CPU inference can take tens of minutes or longer. Add `--disable-tta` for a faster
exploratory run, which changes segmentation predictions. Use a new output folder
for each run, or explicitly add `--overwrite`.

```text
outputs/my-run/
  sr/<case>_0000.nii.gz       super-resolved image (float32)
  segment_raw/<case>.nii.gz  raw-input segmentation (uint8)
  segment_sr/<case>.nii.gz   super-resolved-image segmentation (uint8)
  statistics/case_level_metrics.csv    summary for each raw/SR mask
  statistics/branch_level_metrics.csv  individual retained branches
  run.json                  settings, versions, and model checksums
```

Both masks use **0 = background, 1 = root**. Each mask matches the grid and
orientation of its corresponding image. Both are independent predictions using
the author-confirmed **1 mm inference plans**. The SR target defaults to `1` in
the input header's spatial units (1 mm for mm headers).

The input folder is processed non-recursively. CSVs identify each input by
`case_id` and each mask by `segmentation` (`raw` or `sr`). They report volume
(mm³), branch count and length (mm), thickness (mm), and flush angle (degrees).
By default, traits use the largest 6-connected component with holes filled;
add `--no-lcc` to analyze all original foreground voxels. The saved masks stay unchanged.

The default root top is at low indices on **input voxel axis 2**. Use
`--top-axis 0`, `1`, or `2` and `--top-is-high` for another orientation.
The pipeline carries this physical direction into the SR mask. Read the
[trait definitions](https://github.com/hongweilibran/DeepRoot/blob/main/docs/TRAITS.md)
for the filtering defaults and measurement limitations.

To analyze existing binary masks without neural-network inference:

```bash
docker run --rm --user "$(id -u):$(id -g)" \
  -v "$PWD/masks:/input:ro" -v "$PWD/outputs:/output" \
  rosenlab/deeproot:0.2.0 traits --input /input --output /output/traits
```

## Useful options

- `--threads 4`: CPU thread count (default 4).
- `--tile-size 64`: reduce SR activation memory, at the cost of more computation.
- `--disable-tta`: faster segmentation for exploratory runs; changes predictions.
- `--overwrite`: replace outputs in an existing result folder.
- `--assume-mm`: explicitly treat unknown NIfTI spatial units as mm for traits.
- `docker run --rm rosenlab/deeproot:0.2.0 pipeline --help`: all pipeline options.

Give Docker sufficient memory for 3D inference. Large images may need substantially
more memory than the smoke test. Native macOS inference was substantially faster
than the ARM64 container in our smoke test; see the repository's
[validation record](https://github.com/hongweilibran/DeepRoot/blob/main/docs/VALIDATION.md)
for timings. This CPU image does not provide CUDA or Apple
Metal acceleration. See the source repository for an optional Ubuntu NVIDIA build.

Version `0.2.0` includes both pretrained models; no separate model download is
required. Native Python inference in a virtual environment is also supported
without Docker; the source repository provides `run_inference.py` and a
GitHub model-download script. Upstream license notices are included at
`/opt/deeproot/THIRD_PARTY_NOTICES.md` and in the source repository.
