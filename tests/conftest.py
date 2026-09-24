import json
from pathlib import Path

import pytest
import torch

from deeproot.sr_network import SRmodel
from deeproot.models import sha256


@pytest.fixture(scope="session", autouse=True)
def limited_threads():
    torch.set_num_threads(2)


@pytest.fixture
def tiny_models(tmp_path, monkeypatch):
    """Small random networks exercise the actual inference path without paper weights."""
    monkeypatch.setenv("nnUNet_compile", "false")
    monkeypatch.setenv("nnUNet_n_proc_DA", "1")
    monkeypatch.setenv("nnUNet_def_n_proc", "2")
    from nnunetv2.utilities.get_network_from_plans import get_network_from_plans

    directory = tmp_path / "models"
    directory.mkdir()
    torch.manual_seed(42)
    architecture = dict(num_filters=4, num_residual_blocks=2, kernel_size=3, use_global_residual=True)
    torch.save({"architecture": architecture, "state_dict": SRmodel(**architecture).state_dict()}, directory / "sr.pth")
    root = Path(__file__).resolve().parents[1]
    plans = json.loads((root / "models/plans.json").read_text())
    config = plans["configurations"]["3d_fullres"]
    config["patch_size"] = [16, 16, 16]
    config["spacing"] = [1., 1., 1.]
    arch = config["architecture"]
    arch["arch_kwargs"].update(n_stages=2, features_per_stage=[4, 8],
                             kernel_sizes=[[3, 3, 3]] * 2, strides=[[1, 1, 1], [2, 2, 2]],
                             n_conv_per_stage=[2, 2], n_conv_per_stage_decoder=[2])
    kwargs = dict(arch["arch_kwargs"], deep_supervision=False)
    network = get_network_from_plans(arch["network_class_name"], kwargs,
                                    arch["_kw_requires_import"], 1, 2, allow_init=False)
    torch.save({"state_dict": network.state_dict(), "configuration": "3d_fullres",
                "trainer_name": "nnUNetTrainer", "mirroring_axes": (0, 1, 2)}, directory / "segment.pth")
    (directory / "plans.json").write_text(json.dumps(plans))
    (directory / "dataset.json").write_text((root / "models/dataset.json").read_text())
    files = {p.name: {"sha256": sha256(p), "bytes": p.stat().st_size} for p in directory.iterdir()}
    (directory / "manifest.json").write_text(json.dumps({"format_version": 1, "files": files}))
    return directory
