import argparse
import csv
import gc
import importlib.metadata
import json
import os
import platform
import time
from pathlib import Path
from dataclasses import asdict

import nibabel as nib
import numpy as np
import torch

from deeproot import __version__
from deeproot.models import verify_models


def resolve_device(requested):
    if requested == "auto":
        requested = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(requested)
    if device.type not in ("cpu", "cuda"):
        raise ValueError("Use cpu or cuda[:N]. This release uses CPU on Apple Silicon.")
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable. Use --device cpu, or install the CUDA build on an NVIDIA host.")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise ValueError(f"CUDA device {device.index} does not exist")
    return device


def case_id(path):
    name = Path(path).name
    if name.endswith(".nii.gz"):
        name = name[:-7]
    elif name.endswith(".nii"):
        name = name[:-4]
    else:
        raise ValueError(f"Input must be .nii or .nii.gz: {path}")
    if name.endswith("_0000"):
        name = name[:-5]
    if not name:
        raise ValueError("Input filename must include a case name")
    return name


def collect_inputs(path, mode):
    path = Path(path)
    if path.is_dir():
        files = sorted(p for p in path.iterdir() if p.is_file() and
                       p.name.endswith((".nii", ".nii.gz")))
    elif path.is_file():
        files = [path]
    else:
        raise FileNotFoundError(f"Input does not exist: {path}")
    if not files:
        raise ValueError(f"No NIfTI images found in {path}")
    names = [case_id(p) for p in files]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate case names (including names differing only by _0000 or .nii.gz)")
    for file in files:
        image = nib.load(file)
        if len(image.shape) not in ((3, 4) if mode == "sr" else (3,)):
            raise ValueError(f"{mode} requires {'3D or 4D' if mode == 'sr' else '3D'} input: {file}")
        if any(n < 1 for n in image.shape):
            raise ValueError(f"Empty image: {file}")
        if not np.isfinite(image.affine).all() or abs(np.linalg.det(image.affine[:3, :3])) < 1e-12:
            raise ValueError(f"Invalid spatial affine: {file}")
    return files


def runtime_info(device):
    packages = {}
    for name in ("torch", "numpy", "nibabel", "scipy", "scikit-image", "SimpleITK", "acvl-utils",
                 "dynamic-network-architectures", "deeproot-nnunet-inference"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = "not installed"
    return {"deeproot": __version__, "python": platform.python_version(),
            "platform": platform.platform(), "machine": platform.machine(),
            "device": str(device), "cuda_available": torch.cuda.is_available(),
            "packages": packages}


def run(args):
    from deeproot import sr, segment, traits

    start = time.monotonic()
    device = resolve_device(args.device)
    if args.command in ("sr", "pipeline"):
        if not np.isfinite(args.target_res) or args.target_res <= 0:
            raise ValueError("--target-res must be positive and finite")
        if not np.isfinite(args.norm_quantile) or not 0 < args.norm_quantile <= 1:
            raise ValueError("--norm-quantile must be in (0, 1]")
        if args.tile_size < 0:
            raise ValueError("--tile-size must be nonnegative")
    inputs = collect_inputs(args.input, args.command)
    stages = ("sr", "segment") if args.command == "pipeline" else (args.command,)
    settings = traits.settings_from_args(args) if "segment" in stages else None
    directions = {p: traits.growth_direction(nib.load(p), settings) for p in inputs} if settings else {}
    manifest = verify_models(args.model_dir, stages)
    output = Path(args.output).resolve()
    jobs = []
    planned = [output / "run.json"]
    if settings:
        planned.extend(traits.csv_paths(output))
    for file in inputs:
        name = case_id(file)
        sr_path = output / "sr" / f"{name}_0000.nii.gz"
        raw_seg_dir = "segment_raw" if args.command == "pipeline" else "segment"
        raw_seg_path = output / raw_seg_dir / f"{name}.nii.gz"
        sr_seg_path = output / "segment_sr" / f"{name}.nii.gz"
        up_path = output / "upscaled" / f"{name}_0000.nii.gz"
        paths = ([sr_path] if "sr" in stages else []) + ([raw_seg_path] if "segment" in stages else [])
        if args.command == "pipeline":
            paths.append(sr_seg_path)
        if getattr(args, "save_upscaled", False):
            paths.append(up_path)
        planned.extend(paths)
        jobs.append((file, sr_path, raw_seg_path, sr_seg_path, up_path))
    input_paths = {p.resolve() for p in inputs}
    for path in planned:
        if path.resolve() in input_paths:
            raise ValueError(f"Output would overwrite an input image: {path}")
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists: {path}; choose another folder or use --overwrite")
    for path in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
    print(f"DeepRoot {__version__}: {args.command}, {len(inputs)} case(s), device={device}", flush=True)
    # Run stages sequentially and release the SR network before loading nnU-Net.
    if "sr" in stages:
        model = sr.load_model(args.model_dir, device)
        for file, sr_path, _, _, up_path in jobs:
            print(f"Super-resolution: {file}", flush=True)
            sr.run_file(file, sr_path, model, device, args.target_res, args.norm_quantile,
                        args.tile_size, args.clip_output, up_path if args.save_upscaled else None)
        del model
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if "segment" in stages:
        predictor = segment.load_predictor(args.model_dir, device, not args.disable_tta, args.verbose)
        for file, sr_path, raw_seg_path, sr_seg_path, _ in jobs:
            print(f"Segmentation of input image: {file}", flush=True)
            segment.run_file(file, raw_seg_path, predictor)
            if args.command == "pipeline":
                print(f"Segmentation of super-resolved image: {sr_path}", flush=True)
                segment.run_file(sr_path, sr_seg_path, predictor)
        del predictor
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        cases, branches = [], []
        for file, _, raw_seg_path, sr_seg_path, _ in jobs:
            masks = [("raw", raw_seg_path)]
            if args.command == "pipeline":
                masks.append(("sr", sr_seg_path))
            for source, path in masks:
                print(f"Root traits ({source}): {path}", flush=True)
                summary, rows = traits.analyze_file(path, case_id(file), source, settings,
                                                   directions[file], path.relative_to(output))
                cases.append(summary)
                branches.extend(rows)
        traits.write_statistics(output, cases, branches)
    report = runtime_info(device)
    report.update({"arguments": vars(args), "model_files": manifest["files"],
                   "inputs": [str(p.resolve()) for p in inputs],
                   "outputs": [str(p) for p in planned if p.name != "run.json"],
                   "seconds": round(time.monotonic() - start, 2)})
    if settings:
        report["traits"] = {"method": "top-down-greedy-paths-v1", "settings": asdict(settings),
                            "length_unit": "mm", "volume_unit": "mm3", "angle_unit": "degrees"}
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Finished in {report['seconds']} seconds. Outputs: {output}", flush=True)


def run_traits(args):
    """Recompute CSVs from existing masks without rerunning neural networks."""
    from deeproot import traits

    start = time.monotonic()
    settings = traits.settings_from_args(args)
    inputs = collect_inputs(args.input, "traits")
    for path in inputs:
        traits.geometry(nib.load(path), settings.assume_mm)
    output = Path(args.output).resolve()
    planned = [output / "run.json", *traits.csv_paths(output)]
    for path in planned:
        if path.exists() and not args.overwrite:
            raise FileExistsError(f"Output exists: {path}; choose another folder or use --overwrite")
    cases, branches = [], []
    for path in inputs:
        print(f"Root traits: {path}", flush=True)
        summary, rows = traits.analyze_file(path, case_id(path), args.segmentation_name, settings, mask_file=path.name)
        cases.append(summary)
        branches.extend(rows)
    traits.write_statistics(output, cases, branches)
    report = runtime_info(torch.device("cpu"))
    report.update(arguments=vars(args), inputs=[str(p.resolve()) for p in inputs],
                  outputs=[str(p) for p in traits.csv_paths(output)],
                  traits={"method": "top-down-greedy-paths-v1", "settings": asdict(settings),
                          "length_unit": "mm", "volume_unit": "mm3", "angle_unit": "degrees"},
                  seconds=round(time.monotonic() - start, 2))
    (output / "run.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"Finished in {report['seconds']} seconds. Outputs: {output}", flush=True)


def smoke_test(args):
    output = Path(args.output).resolve()
    if output.exists() and any(output.iterdir()) and not args.overwrite:
        raise FileExistsError(f"Smoke-test folder is not empty: {output}; use another folder or --overwrite")
    output.mkdir(parents=True, exist_ok=True)
    # Deliberately small synthetic tube; both stages still use the supplied real weights.
    x, y, z = np.meshgrid(*([np.arange(16, dtype=np.float32)] * 3), indexing="ij")
    data = 10 + 100 * np.exp(-((x - 8) ** 2 + (y - 8) ** 2) / 5) * (1 + z / 32)
    affine = np.diag([2., 2., 2., 1.])
    affine[:3, 3] = [-15, 4, 8]
    input_file = output / "smoke_0000.nii.gz"
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm")
    nib.save(image, input_file)
    pipeline = argparse.Namespace(**vars(args))
    pipeline.command = "pipeline"
    pipeline.input = str(input_file)
    pipeline.output = str(output / "results")
    pipeline.target_res = 1.0
    pipeline.norm_quantile = 0.999
    pipeline.tile_size = 96
    pipeline.clip_output = False
    pipeline.save_upscaled = False
    pipeline.disable_tta = True
    pipeline.verbose = False
    run(pipeline)
    sr = nib.load(output / "results/sr/smoke_0000.nii.gz")
    raw_mask = nib.load(output / "results/segment_raw/smoke.nii.gz")
    sr_mask = nib.load(output / "results/segment_sr/smoke.nii.gz")
    if sr.shape != (32, 32, 32) or sr_mask.shape != sr.shape or raw_mask.shape != data.shape:
        raise RuntimeError("Smoke test failed: unexpected output dimensions")
    expected_affine = affine.copy()
    expected_affine[:3, :3] /= 2
    expected_affine[:3, 3] -= 0.5
    if (not np.allclose(sr.affine, expected_affine)
            or not np.allclose(sr_mask.affine, sr.affine)
            or not np.allclose(raw_mask.affine, affine)):
        raise RuntimeError("Smoke test failed: spatial geometry changed")
    if (not np.isfinite(sr.get_fdata()).all()
            or not np.isin(raw_mask.get_fdata(), [0, 1]).all()
            or not np.isin(sr_mask.get_fdata(), [0, 1]).all()):
        raise RuntimeError("Smoke test failed: invalid intensities or labels")
    with (output / "results/statistics/case_level_metrics.csv").open() as stream:
        summaries = list(csv.DictReader(stream))
    if len(summaries) != 2 or {r["segmentation"] for r in summaries} != {"raw", "sr"}:
        raise RuntimeError("Smoke test failed: expected one trait summary for each mask")
    for row, mask in zip(summaries, (raw_mask, sr_mask)):
        volume = np.count_nonzero(mask.get_fdata()) * abs(np.linalg.det(mask.affine[:3, :3]))
        if not np.isclose(float(row["mask_volume_mm3"]), volume):
            raise RuntimeError("Smoke test failed: trait volume disagrees with the segmentation mask")
    print("Smoke test PASSED: SR image, raw-input mask, SR-image mask, and trait CSVs; correct geometry, labels, and volumes.")
    print("This is an execution check; it does not measure segmentation accuracy.")


def main(argv=None):
    from deeproot import traits

    parser = argparse.ArgumentParser(description="DeepRoot: low-field root MRI inference")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    for command in ("sr", "segment", "pipeline", "traits", "doctor", "smoke-test"):
        description = ("Save the super-resolved image plus independent segmentations of the raw input "
                       "and the super-resolved image, plus root-trait CSVs for both masks." if command == "pipeline" else None)
        p = sub.add_parser(command, description=description)
        if command != "traits":
            p.add_argument("--model-dir", default=os.environ.get("DEEPROOT_MODELS", "models"))
            p.add_argument("--device", default="auto", help="auto (CUDA if available, otherwise CPU), cpu, cuda[:N]")
        p.add_argument("--threads", type=int, default=4, help="CPU threads (default: 4)")
        if command == "doctor":
            continue
        p.add_argument("--output", required=True, help="Output directory")
        p.add_argument("--overwrite", action="store_true")
        if command == "smoke-test":
            continue
        p.add_argument("--input", required=True, help="A NIfTI file or folder (non-recursive)")
        if command in ("segment", "pipeline", "traits"):
            traits.add_arguments(p)
        if command == "traits":
            p.add_argument("--segmentation-name", default="mask", help="Source label written to CSVs (default: mask)")
        if command in ("sr", "pipeline"):
            p.add_argument("--target-res", type=float, default=1.0, help="Isotropic voxel size in input header units (default: 1)")
            p.add_argument("--norm-quantile", type=float, default=0.999)
            p.add_argument("--tile-size", type=int, default=96, help="SR core edge length; 0 uses a full volume (default: 96)")
            p.add_argument("--clip-output", action="store_true", help="Clip negative SR predictions (off by default)")
            p.add_argument("--save-upscaled", action="store_true", help="Also save linear interpolation before the CNN")
        if command in ("segment", "pipeline"):
            p.add_argument("--disable-tta", action="store_true", help="Disable segmentation mirror augmentation; faster, changes predictions")
            p.add_argument("--verbose", action="store_true")
    args = parser.parse_args(argv)
    try:
        if args.threads < 1:
            raise ValueError("--threads must be positive")
        os.environ["nnUNet_def_n_proc"] = str(args.threads)
        os.environ["nnUNet_n_proc_DA"] = "1"
        torch.set_num_threads(args.threads)
        if args.command == "traits":
            run_traits(args)
        elif args.command == "doctor":
            device = resolve_device(args.device)
            info = runtime_info(device)
            verify_models(args.model_dir)
            from deeproot.segment import load_predictor
            from deeproot.sr import load_model
            load_model(args.model_dir, torch.device("cpu"))
            load_predictor(args.model_dir, torch.device("cpu"), tta=False)
            info["models"] = "checksums and both network state dictionaries OK"
            print(json.dumps(info, indent=2))
        elif args.command == "smoke-test":
            smoke_test(args)
        else:
            run(args)
    except (ValueError, FileNotFoundError, FileExistsError, RuntimeError) as exc:
        parser.exit(1, f"DeepRoot error: {exc}\n")


if __name__ == "__main__":
    main()
