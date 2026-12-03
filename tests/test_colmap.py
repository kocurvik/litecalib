"""`Calibration.to_colmap`: COLMAP projects and unprojects like LiteCalib's camera model, for every exportable
camera. Skipped without pycolmap (``pip install litecalib[test]``)."""

import math

import numpy as np
import pytest
import torch

from litecalib import Calibration

pycolmap = pytest.importorskip("pycolmap")

# cam_id -> (distortion coefficients, largest ray angle off the optical axis in degrees)
CAMERAS = {
    "pinhole": ([], 60),
    "radial:1": ([-0.1], 50),
    "radial:2": ([-0.1, 0.02], 50),
    "radial:3": ([-0.1, 0.02, -0.003], 50),
    "kb:1": ([0.05], 85),
    "kb:2": ([0.05, -0.01], 85),
    "kb:3": ([0.05, -0.01, 0.005], 85),
    "kb:4": ([0.05, -0.01, 0.005, -0.001], 85),
    "division:1": ([-0.3], 80),
    "ucm": ([0.8], 85),
}


def random_rays(max_deg: float, n: int = 500, seed: int = 0) -> np.ndarray:
    """(n, 3) unit rays at most `max_deg` off the optical axis."""
    rng = np.random.default_rng(seed)
    theta = np.deg2rad(max_deg) * np.sqrt(rng.uniform(0, 1, n))
    phi = rng.uniform(0, 2 * math.pi, n)
    return np.stack((np.sin(theta) * np.cos(phi), np.sin(theta) * np.sin(phi), np.cos(theta)), axis=-1)


@pytest.mark.parametrize("square", [True, False], ids=["square", "two_focals"])
@pytest.mark.parametrize("cam_id", list(CAMERAS))
def test_projection_matches(cam_id, square):
    k, max_deg = CAMERAS[cam_id]
    fx, fy = (500.0, 500.0) if square else (500.0, 530.0)
    calib = Calibration(cam_id, torch.tensor([[fx, fy, 331.0, 236.0] + k], dtype=torch.float64), (480, 640), 1,
                        square_pixels=square)
    cam = calib.to_colmap()
    assert (cam.width, cam.height) == (640, 480)

    rays = random_rays(max_deg)
    uv, valid = calib.camera.project(calib.intrinsics, torch.from_numpy(rays)[None])
    uv = uv[0].numpy()
    assert valid is None or bool(valid.all())
    np.testing.assert_allclose(cam.img_from_cam(rays), uv, atol=1e-8)

    xy = cam.cam_from_img(uv)  # COLMAP's normalized coordinates (X / Z, Y / Z)
    np.testing.assert_allclose(xy, rays[:, :2] / rays[:, 2:], atol=1e-8)


def test_model_override():
    calib = Calibration("radial:1", torch.tensor([[500.0, 530.0, 331.0, 236.0, -0.1]], dtype=torch.float64),
                        (480, 640), 1)
    cam = calib.to_colmap("FULL_OPENCV", camera_id=7)
    assert cam.model.name == "FULL_OPENCV" and cam.camera_id == 7 and cam.has_prior_focal_length
    rays = random_rays(50)
    uv, _ = calib.camera.project(calib.intrinsics, torch.from_numpy(rays)[None])
    np.testing.assert_allclose(cam.img_from_cam(rays), uv[0].numpy(), atol=1e-8)


def test_several_cameras():
    rows = [[500.0, 500.0, 320.0, 240.0, 0.05], [600.0, 600.0, 320.0, 240.0, -0.02]]
    calib = Calibration("kb:1", torch.tensor(rows, dtype=torch.float64), (480, 640), 2, square_pixels=True)
    with pytest.raises(ValueError):
        calib.to_colmap()
    cams = calib.to_colmap_cameras(start_id=3)
    assert [c.camera_id for c in cams] == [3, 4]
    assert [c.model.name for c in cams] == ["SIMPLE_RADIAL_FISHEYE"] * 2
    assert calib[1].to_colmap().params[0] == 600.0
    assert all(c.has_prior_focal_length for c in cams)
    assert not any(c.has_prior_focal_length for c in calib.to_colmap_cameras(prior_focal_length=False))
    assert not calib[0].to_colmap(prior_focal_length=False).has_prior_focal_length
