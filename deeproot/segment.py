"""Restore the supplied standard nnU-Net architecture without training imports."""
import json
import os
from pathlib import Path

import numpy as np
import torch

from deeproot.models import load_weights


def load_predictor(directory, device, tta=True, verbose=False):
    os.environ["nnUNet_compile"] = "false"
    # Pretrained inference never reads or writes these training locations.
    for name in ("nnUNet_raw", "nnUNet_preprocessed", "nnUNet_results"):
        os.environ.setdefault(name, "/tmp/deeproot-unused")
    from nnunetv2.inference.predict_from_raw_data import nnUNetPredictor
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans
    from nnunetv2.utilities.plans_handling.plans_handler import PlansManager

    directory = Path(directory)
    artifact = load_weights(directory / "segment.pth")
    plans = PlansManager(json.loads((directory / "plans.json").read_text()))
    dataset = json.loads((directory / "dataset.json").read_text())
    config = plans.get_configuration(artifact["configuration"])
    if config.previous_stage_name is not None:
        raise ValueError("Cascaded models require a previous-stage mask and are not supported")
    kwargs = dict(config.network_arch_init_kwargs)
    kwargs["deep_supervision"] = False
    network = get_network_from_plans(
        config.network_arch_class_name, kwargs, config.network_arch_init_kwargs_req_import,
        len(dataset["channel_names"]), plans.get_label_manager(dataset).num_segmentation_heads,
        allow_init=False,
    )
    network.load_state_dict(artifact["state_dict"], strict=True)
    predictor = nnUNetPredictor(
        device=device, perform_everything_on_device=device.type == "cuda",
        use_mirroring=tta, tile_step_size=0.5, use_gaussian=True,
        verbose=verbose, verbose_preprocessing=verbose, allow_tqdm=True,
    )
    predictor.manual_initialization(
        network, plans, config, [artifact["state_dict"]], dataset,
        artifact["trainer_name"], artifact["mirroring_axes"],
    )
    return predictor


def run_file(input_path, output_path, predictor):
    # Use the trained reader for the original SimpleITK axis and spacing conventions.
    reader = predictor.plans_manager.image_reader_writer_class()
    data, properties = reader.read_images([str(input_path)])
    if data.ndim != 4 or data.shape[0] != 1:
        raise ValueError("Segmentation requires one 3D image per case")
    if not np.isfinite(data).all():
        raise ValueError(f"Segmentation input contains NaN or infinity: {input_path}")
    # Sequential preprocessing/export avoids multiprocessing spawn and IPC issues on macOS.
    segmentation = predictor.predict_single_npy_array(data, properties)
    if not np.isin(segmentation, [0, 1]).all():
        raise RuntimeError("Unexpected segmentation labels; expected background=0 and root=1")
    reader.write_seg(segmentation, str(output_path), properties)
