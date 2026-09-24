import json
import csv

import nibabel as nib
import numpy as np
import pytest

from deeproot.cli import case_id, collect_inputs, main, resolve_device
from deeproot.models import verify_models


def test_cli_pipeline_with_real_nnunet_preprocessing(tmp_path, tiny_models):
    source = tmp_path / "root_0000.nii.gz"
    image = nib.Nifti1Image(np.random.default_rng(10).uniform(1, 100, (8, 9, 10)).astype(np.float32),
                           np.diag([-2., 2., 2., 1.]))
    image.header.set_xyzt_units("mm")
    nib.save(image, source)
    output = tmp_path / "output"
    args = ["pipeline", "--model-dir", str(tiny_models), "--input", str(source),
            "--output", str(output), "--device", "cpu", "--threads", "2", "--disable-tta"]
    main(args)
    sr = nib.load(output / "sr/root_0000.nii.gz")
    raw_seg = nib.load(output / "segment_raw/root.nii.gz")
    sr_seg = nib.load(output / "segment_sr/root.nii.gz")
    assert sr.shape == sr_seg.shape == (16, 18, 20)
    assert raw_seg.shape == image.shape == (8, 9, 10)
    np.testing.assert_allclose(sr.affine, sr_seg.affine)
    np.testing.assert_allclose(image.affine, raw_seg.affine)
    assert np.isfinite(sr.get_fdata()).all()
    assert set(np.unique(raw_seg.get_fdata())) <= {0, 1}
    assert set(np.unique(sr_seg.get_fdata())) <= {0, 1}
    report = json.loads((output / "run.json").read_text())
    assert report["arguments"]["disable_tta"] is True
    assert report["model_files"]["segment.pth"]["sha256"]
    assert len(report["outputs"]) == 5
    assert {str(output / p) for p in ("sr/root_0000.nii.gz", "segment_raw/root.nii.gz",
                                    "segment_sr/root.nii.gz", "statistics/case_level_metrics.csv",
                                    "statistics/branch_level_metrics.csv")} == set(report["outputs"])
    with (output / "statistics/case_level_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["case_id"], r["segmentation"]) for r in rows] == [("root", "raw"), ("root", "sr")]
    for row, mask in zip(rows, (raw_seg, sr_seg)):
        assert float(row["mask_volume_mm3"]) == pytest.approx(
            np.count_nonzero(mask.get_fdata()) * abs(np.linalg.det(mask.affine[:3, :3])))
    # Each pipeline mask must agree with an independent standalone prediction
    # of its own source image (not a resized prediction of the other source).
    for name, input_image, expected_mask in (("raw", source, raw_seg),
                                            ("sr", output / "sr/root_0000.nii.gz", sr_seg)):
        standalone = tmp_path / f"standalone-{name}"
        main(["segment", "--model-dir", str(tiny_models), "--input", str(input_image),
              "--output", str(standalone), "--device", "cpu", "--threads", "2", "--disable-tta"])
        actual_mask = nib.load(standalone / "segment/root.nii.gz")
        np.testing.assert_array_equal(actual_mask.get_fdata(), expected_mask.get_fdata())
    with pytest.raises(SystemExit) as error:
        main(args)
    assert error.value.code == 1  # Never silently overwrite results.


def test_smoke_test_validates_all_three_outputs(tmp_path, tiny_models, capsys):
    main(["smoke-test", "--model-dir", str(tiny_models), "--output", str(tmp_path / "smoke"),
          "--device", "cpu", "--threads", "2"])
    assert "Smoke test PASSED" in capsys.readouterr().out


def test_folder_pipeline_pairs_statistics_with_each_case_and_mask(tmp_path, tiny_models):
    inputs = tmp_path / "inputs"
    inputs.mkdir()
    for name in ("plant_a", "plant_b"):
        data = np.random.default_rng(1).uniform(1, 100, (6, 7, 8)).astype(np.float32)
        image = nib.Nifti1Image(data, np.diag([2., 2., -2., 1.]))
        image.header.set_xyzt_units("mm")
        nib.save(image, inputs / f"{name}_0000.nii.gz")
    output = tmp_path / "out"
    main(["pipeline", "--model-dir", str(tiny_models), "--input", str(inputs),
          "--output", str(output), "--device", "cpu", "--threads", "2", "--disable-tta"])
    with (output / "statistics/case_level_metrics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {(r["case_id"], r["segmentation"]) for r in rows} == {
        (case, source) for case in ("plant_a", "plant_b") for source in ("raw", "sr")}
    for row in rows:
        assert (output / row["mask_file"]).is_file()
        assert row["mask_top_is_high"] == ("True" if row["segmentation"] == "sr" else "False")
    assert len(json.loads((output / "run.json").read_text())["outputs"]) == 8


def test_corrupt_weights_are_rejected_before_loading(tiny_models):
    verify_models(tiny_models)
    with (tiny_models / "sr.pth").open("ab") as stream:
        stream.write(b"corrupt")
    with pytest.raises(ValueError, match="checksum mismatch"):
        verify_models(tiny_models)


def test_input_guards(tmp_path):
    data = np.zeros((4, 5, 6), dtype=np.float32)
    for name in ("case.nii.gz", "case_0000.nii.gz"):
        nib.save(nib.Nifti1Image(data, np.eye(4)), tmp_path / name)
    with pytest.raises(ValueError, match="Duplicate case"):
        collect_inputs(tmp_path, "pipeline")
    image4d = tmp_path / "time.nii.gz"
    nib.save(nib.Nifti1Image(data[..., None], np.eye(4)), image4d)
    with pytest.raises(ValueError, match="requires 3D"):
        collect_inputs(image4d, "segment")
    assert collect_inputs(image4d, "sr") == [image4d]
    assert case_id("my_case_0000.nii.gz") == "my_case"
    with pytest.raises(ValueError, match="CPU on Apple Silicon"):
        resolve_device("mps")


@pytest.mark.parametrize("option,value", [("--target-res", "0"), ("--target-res", "nan"),
                                         ("--norm-quantile", "1.2"), ("--tile-size", "-1")])
def test_invalid_sr_parameters_fail_before_creating_outputs(tmp_path, option, value):
    output = tmp_path / "output"
    with pytest.raises(SystemExit) as error:
        main(["sr", "--input", "missing.nii.gz", "--output", str(output), option, value])
    assert error.value.code == 1
    assert not output.exists()
