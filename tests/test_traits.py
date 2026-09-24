import csv
import json

import nibabel as nib
import numpy as np
import pytest

from deeproot.cli import main
from deeproot.traits import (Settings, analyze_file, assign_voxels, extract_paths,
                             filter_dominant, flush_angle, geometry, growth_direction)


def save_mask(tmp_path, data, affine=None, name="root.nii.gz", unit="mm"):
    image = nib.Nifti1Image(np.asarray(data, dtype=np.uint8), np.eye(4) if affine is None else affine)
    image.header.set_xyzt_units(unit)
    path = tmp_path / name
    nib.save(image, path)
    return path


def test_straight_anisotropic_root_has_known_length_volume_diameter_and_angle(tmp_path):
    mask = np.zeros((7, 7, 9), dtype=np.uint8)
    mask[3, 3, 1:8] = 1
    path = save_mask(tmp_path, mask, np.diag([2., 3., 4., 1.]))
    summary, branches = analyze_file(path, "root", "raw", Settings())
    assert summary["mask_volume_mm3"] == pytest.approx(7 * 24)
    assert summary["whole_tree_volume_mm3"] == pytest.approx(7 * 24)
    assert summary["total_branch_length_mm"] == pytest.approx(6 * 4)
    assert summary["num_branches"] == 1
    assert summary["mean_branch_thickness_mm"] == pytest.approx(4)
    assert summary["mean_flush_angle_deg"] == pytest.approx(0, abs=1e-5)
    assert branches[0]["branch_volume_mm3"] == pytest.approx(7 * 24)


def test_paths_on_first_slice_are_not_discarded():
    mask = np.zeros((8, 3, 3), dtype=bool)
    mask[1:7, 1, 0] = True
    labels, lengths, _ = extract_paths(mask, np.array([2., 1., 1.]))
    assert lengths == {1: 10.}
    assert np.count_nonzero(labels) == 6


def test_nearest_branch_assignment_uses_physical_spacing():
    labels = np.zeros((3, 5, 1), dtype=np.uint32)
    labels[0, 1, 0] = 1
    labels[1, 3, 0] = 2
    result = assign_voxels(labels, np.ones_like(labels, dtype=bool), [5., 1., 1.])
    assert result[1, 1, 0] == 2  # 2 mm to branch 2, versus 5 mm to branch 1.


def test_angle_uses_physical_spacing_and_is_rotation_invariant():
    coords = np.array([[0, 0, 0], [1, 0, 1], [2, 0, 2], [3, 0, 3]])
    matrix = np.diag([2., 1., 1.])
    direction = np.array([0., 0., 1.])
    expected = np.degrees(np.arctan(2))
    assert flush_angle(coords, matrix, direction, 10.) == pytest.approx(expected)
    rotation = np.array([[0., -1., 0.], [0., 0., 1.], [-1., 0., 0.]])
    assert flush_angle(coords, rotation @ matrix, rotation @ direction, 10.) == pytest.approx(expected)


def test_growth_direction_survives_raw_to_sr_axis_permutation_and_flip(tmp_path):
    mask = np.zeros((11, 7, 7), dtype=np.uint8)
    mask[1:10, 3, 3] = 1
    affine = np.array([[0., 0., -2., 12.], [0., 2., 0., 0.], [-3., 0., 0., 30.], [0., 0., 0., 1.]])
    raw = save_mask(tmp_path, mask, affine)
    image = nib.load(raw)
    canonical = nib.as_closest_canonical(image)
    sr = tmp_path / "canonical.nii.gz"
    nib.save(canonical, sr)
    settings = Settings(top_axis=0)
    direction = growth_direction(image, settings)
    before, _ = analyze_file(raw, "root", "raw", settings, direction)
    after, _ = analyze_file(sr, "root", "sr", settings, direction)
    for field in ("mask_volume_mm3", "total_branch_length_mm", "mean_branch_thickness_mm", "mean_flush_angle_deg"):
        assert after[field] == pytest.approx(before[field])
    assert after["mask_top_axis"] == 2
    assert after["mask_top_is_high"] is True


def test_lcc_and_hole_filling_are_explicit_and_do_not_change_input(tmp_path):
    mask = np.zeros((11, 11, 11), dtype=np.uint8)
    mask[2:7, 2:7, 2:7] = 1
    mask[4, 4, 4] = 0
    mask[9, 9, 9] = 1
    path = save_mask(tmp_path, mask)
    original = path.read_bytes()
    default, _ = analyze_file(path, "root", "raw", Settings())
    all_components, _ = analyze_file(path, "root", "raw", Settings(no_lcc=True))
    assert default["num_components"] == 2
    assert default["input_voxel_count"] == 125
    assert default["analyzed_voxel_count"] == 125  # Largest component + filled hole.
    assert all_components["analyzed_voxel_count"] == 125  # All original foreground, no filling.
    assert path.read_bytes() == original


def test_dominant_filter_preserves_longest_and_lateral_paths():
    labels = np.array([1, 2, 3, 4], dtype=np.uint32)
    lengths = {1: 40., 2: 9., 3: 5., 4: 10.}
    types = {1: "dominant", 2: "dominant", 3: "lateral", 4: "dominant"}
    output, kept, _ = filter_dominant(labels, lengths, types, Settings())
    assert set(kept) == {1, 3, 4}
    np.testing.assert_array_equal(output, [1, 0, 3, 4])


@pytest.mark.parametrize("unit,factor", [("mm", 1.), ("meter", .001), ("micron", 1000.)])
def test_spatial_units_are_converted_to_mm(tmp_path, unit, factor):
    mask = np.zeros((5, 5, 7), dtype=np.uint8)
    mask[2, 2, 1:6] = 1
    affine = np.diag([factor, factor, 2 * factor, 1.])
    path = save_mask(tmp_path, mask, affine, unit=unit)
    summary, _ = analyze_file(path, "root", "raw", Settings())
    assert summary["mask_volume_mm3"] == pytest.approx(10.)
    assert summary["total_branch_length_mm"] == pytest.approx(8.)


def test_unknown_units_need_explicit_assumption_and_shear_is_rejected(tmp_path):
    path = save_mask(tmp_path, np.zeros((3, 3, 3)), unit="unknown")
    with pytest.raises(ValueError, match="--assume-mm"):
        geometry(nib.load(path))
    assert geometry(nib.load(path), assume_mm=True)[2] is True
    affine = np.eye(4)
    affine[0, 1] = .2
    path = save_mask(tmp_path, np.zeros((3, 3, 3)), affine)
    with pytest.raises(ValueError, match="sheared"):
        geometry(nib.load(path))


def test_empty_and_single_voxel_masks_have_honest_csv_statuses(tmp_path):
    inputs = tmp_path / "input"
    inputs.mkdir()
    mask = np.zeros((5, 5, 5), dtype=np.uint8)
    save_mask(inputs, mask, name="empty.nii.gz")
    mask[2, 2, 2] = 1
    save_mask(inputs, mask, name="single.nii.gz")
    output = tmp_path / "out"
    args = ["traits", "--input", str(inputs), "--output", str(output), "--segmentation-name", "raw"]
    main(args)
    with (output / "statistics/case_level_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [r["status"] for r in rows] == ["empty_mask", "no_retained_branches"]
    assert [r["mean_flush_angle_deg"] for r in rows] == ["", ""]
    assert rows[1]["unassigned_volume_mm3"] == "1.0"
    with (output / "statistics/branch_level_metrics.csv").open() as stream:
        reader = csv.DictReader(stream)
        assert "branch_volume_mm3" in reader.fieldnames
        assert list(reader) == []
    assert json.loads((output / "run.json").read_text())["traits"]["settings"]["top_axis"] == 2
    with pytest.raises(SystemExit):
        main(args)


def test_nonbinary_mask_is_rejected_without_statistics(tmp_path):
    path = save_mask(tmp_path, np.full((4, 4, 4), 2))
    output = tmp_path / "out"
    with pytest.raises(SystemExit):
        main(["traits", "--input", str(path), "--output", str(output)])
    assert not output.exists()


@pytest.mark.parametrize("settings", [Settings(min_branch_length=-1), Settings(dominant_min_fraction=2),
                                    Settings(flush_angle_local_length=0), Settings(dominant_min_length=float("nan"))])
def test_invalid_trait_parameters_are_rejected(settings):
    with pytest.raises(ValueError):
        settings.validate()
