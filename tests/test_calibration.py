"""`Calibration` indexing and serialization, and the COLMAP parameters (no pycolmap needed)."""

import pytest
import torch

from litecalib import Calibration
from litecalib.colmap import colmap_params, write_cameras_txt


def make(cam_id="radial:1", rows=((500.0, 500.5, 330.0, 235.0, -0.1), (600.0, 600.5, 320.0, 240.0, 0.05)), **kw):
    return Calibration(cam_id, torch.tensor(rows, dtype=torch.float64), (480, 640), len(rows), **kw)


def test_indexing():
    calib = make()
    assert len(calib) == 2
    assert calib[-1].intrinsics[0, 0] == 600.0
    assert calib[1].intrinsics[0, 0] == 600.0
    with pytest.raises(IndexError):
        calib[2]
    with pytest.raises(IndexError):
        calib[-3]


def test_iteration_ends():
    calib = make(square_pixels=True)
    cams = list(calib)
    assert [c.intrinsics[0, 0].item() for c in cams] == [500.0, 600.0]
    assert all(len(c) == 1 and c.square_pixels for c in cams)


def test_dict_round_trip():
    calib = make(square_pixels=True)
    back = Calibration.from_dict(calib.to_dict())
    assert back.square_pixels and torch.equal(back.intrinsics, calib.intrinsics)
    old = calib.to_dict()
    del old["square_pixels"]
    assert not Calibration.from_dict(old).square_pixels


@pytest.mark.parametrize("cam_id, k, square, expected", [
    ("pinhole", [], True, "SIMPLE_PINHOLE"),
    ("pinhole", [], False, "PINHOLE"),
    ("radial:1", [-0.1], True, "SIMPLE_RADIAL"),
    ("radial:1", [-0.1], False, "OPENCV"),
    ("radial:2", [-0.1, 0.02], True, "RADIAL"),
    ("radial:2", [-0.1, 0.02], False, "OPENCV"),
    ("radial:3", [-0.1, 0.02, -0.003], True, "FULL_OPENCV"),
    ("kb:1", [0.05], True, "SIMPLE_RADIAL_FISHEYE"),
    ("kb:2", [0.05, -0.01], True, "RADIAL_FISHEYE"),
    ("kb:2", [0.05, -0.01], False, "OPENCV_FISHEYE"),
    ("kb:4", [0.05, -0.01, 0.005, -0.001], True, "OPENCV_FISHEYE"),
    ("division:1", [-0.3], True, "SIMPLE_DIVISION"),
    ("division:1", [-0.3], False, "DIVISION"),
    ("ucm", [0.8], True, "EUCM"),
])
def test_default_model(cam_id, k, square, expected):
    model, params = colmap_params(cam_id, [500.0, 500.2, 330.0, 235.0] + k, square)
    assert model == expected
    if expected.startswith("SIMPLE_") or expected in ("RADIAL", "RADIAL_FISHEYE"):
        assert params[0] == pytest.approx(500.1)


def test_parameter_layout():
    assert colmap_params("radial:1", [500, 510, 330, 235, -0.1], model="OPENCV") == (
        "OPENCV", [500, 510, 330, 235, -0.1, 0, 0, 0])
    assert colmap_params("radial:3", [500, 510, 330, 235, -0.1, 0.02, -0.003]) == (
        "FULL_OPENCV", [500, 510, 330, 235, -0.1, 0.02, 0, 0, -0.003, 0, 0, 0])
    model, params = colmap_params("ucm", [500, 510, 330, 235, 1.0])
    assert model == "EUCM" and params == pytest.approx([250, 255, 330, 235, 0.5, 1.0])


@pytest.mark.parametrize("cam_id, k, square, model", [
    ("division:2", [-0.3, 0.01], True, None),  # no COLMAP division model with two coefficients
    ("radial:1", [-0.1], False, "SIMPLE_RADIAL"),  # two focal lengths fitted
    ("radial:3", [-0.1, 0.02, -0.003], True, "OPENCV"),  # no k3
    ("kb:1", [0.05], True, "SIMPLE_RADIAL"),  # another family
    ("pinhole", [], True, "SIMPLE_RADIAL_FISHEYE"),  # equidistant, not a pinhole
    ("radial:1", [-0.1], True, "NOT_A_MODEL"),
])
def test_not_exact(cam_id, k, square, model):
    with pytest.raises(ValueError):
        colmap_params(cam_id, [500.0, 500.0, 330.0, 235.0] + k, square, model)


def test_pinhole_as_distortion_model():
    assert colmap_params("pinhole", [500, 510, 330, 235], model="OPENCV") == (
        "OPENCV", [500, 510, 330, 235, 0, 0, 0, 0])


def test_cameras_txt(tmp_path):
    calib = make(square_pixels=True)
    rows = [(i + 1, m, 640, 480, p) for i, (m, p) in enumerate(calib.colmap_params())]
    write_cameras_txt(tmp_path / "cameras.txt", rows)
    lines = [ln for ln in (tmp_path / "cameras.txt").read_text().splitlines() if not ln.startswith("#")]
    assert lines[0].split()[:4] == ["1", "SIMPLE_RADIAL", "640", "480"]
    assert [float(v) for v in lines[1].split()[4:]] == [600.25, 320.0, 240.0, 0.05]


@pytest.mark.parametrize("cam_id, p, square", [
    ("eucm", [500.0, 500.0, 330.0, 235.0, 0.5, 1.0], False),  # no COLMAP export (was a KeyError)
    ("fov", [500.0, 500.0, 330.0, 235.0, 0.5], False),
    ("ucm", [500.0, 500.0, 330.0, 235.0, -0.05], False),  # EUCM's alpha would be negative
    ("radial:1", [500.0, 560.0, 330.0, 235.0, -0.1], True),  # one focal length for 500 and 560
])
def test_rejected(cam_id, p, square):
    with pytest.raises(ValueError):
        colmap_params(cam_id, p, square)


def test_cli_rejects_before_calibrating(tmp_path, capsys):
    from litecalib.cli import main

    # fails on the camera model before the image (which does not exist) is read or the network is loaded
    with pytest.raises(SystemExit) as e:
        main([str(tmp_path / "missing.jpg"), "--cam", "division:2", "--colmap", str(tmp_path / "cameras.txt")])
    assert e.value.code == 2
    assert "division:2" in capsys.readouterr().err
    assert not (tmp_path / "cameras.txt").exists()
