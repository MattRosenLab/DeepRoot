import nibabel as nib
import numpy as np
import pytest
import torch

from deeproot.sr_network import SRmodel
from deeproot.sr import predict_tiled, receptive_field_radius, robust_scale, run_file


@pytest.mark.parametrize("global_residual", [True, False])
def test_tiling_matches_full_volume_at_seams_and_edges(global_residual):
    torch.manual_seed(7)
    model = SRmodel(4, 2, 3, use_global_residual=global_residual).eval()
    image = torch.randn(23, 19, 17)
    full = predict_tiled(model, image, torch.device("cpu"), tile_size=0)
    tiled = predict_tiled(model, image, torch.device("cpu"), tile_size=8)
    torch.testing.assert_close(tiled, full, rtol=1e-5, atol=1e-6)
    assert receptive_field_radius(SRmodel(4, 16, 3)) == 35


def test_normalization_matches_original_quantile():
    torch.manual_seed(3)
    data = torch.randn(23, 19, 17) * 100
    data[0, 0, :3] = torch.tensor([float("nan"), float("inf"), -float("inf")])
    actual, scale = robust_scale(data, 0.999)
    expected = torch.nan_to_num(data, nan=0, posinf=0, neginf=0).clamp_min(0)
    expected_scale = torch.quantile(expected.flatten(), 0.999).clamp_min(1e-8)
    torch.testing.assert_close(actual, expected / expected_scale, rtol=1e-5, atol=1e-6)
    assert scale == pytest.approx(float(expected_scale), rel=1e-5)
    zeros, scale = robust_scale(torch.zeros(4, 4, 4), 0.999)
    assert not zeros.any() and scale == 1e-8


@pytest.mark.parametrize("frames", [None, 1, 2])
def test_sr_preserves_geometry_units_and_frame_dimension(tmp_path, frames):
    # Identity restoration isolates interpolation and header behavior.
    model = SRmodel(2, 1, 3, use_global_residual=True).eval()
    for param in model.parameters():
        torch.nn.init.zeros_(param)
    data = np.ones((5, 6, 7) + (() if frames is None else (frames,)), dtype=np.float32) * 30
    affine = np.diag([-2., 3., 2., 1.])
    affine[:3, 3] = [12, 4, -7]
    image = nib.Nifti1Image(data, affine)
    image.header.set_xyzt_units("mm", "sec")
    source = tmp_path / "input.nii.gz"
    output = tmp_path / "output.nii.gz"
    nib.save(image, source)
    run_file(source, output, model, torch.device("cpu"), tile_size=8)
    result = nib.load(output)
    assert result.shape == (10, 18, 14) + (() if frames is None else (frames,))
    np.testing.assert_allclose(result.get_fdata(), 30, atol=1e-5)
    np.testing.assert_allclose(nib.affines.voxel_sizes(result.affine), [1, 1, 1])
    assert result.header.get_xyzt_units() == ("mm", "sec")
    # Centre of the physical extent is unchanged, including the original flipped axis.
    old_center = nib.affines.apply_affine(affine, (np.array(data.shape[:3]) - 1) / 2)
    new_center = nib.affines.apply_affine(result.affine, (np.array(result.shape[:3]) - 1) / 2)
    np.testing.assert_allclose(new_center, old_center)
