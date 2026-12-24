"""Image inputs and the network's default precision (random weights, no download)."""

import numpy as np
import pytest
import torch
from PIL import Image

from litecalib.predictor import Calibrator, build_network, default_dtype, to_batch, to_tensor

CONFIG = {"arch": "litecalib", "backbone": "vits14", "K": 5, "profile": "field", "field_repr": "fov"}


@pytest.fixture(scope="module")
def array():
    return np.random.default_rng(0).integers(0, 256, (120, 160, 3), dtype=np.uint8)


def test_inputs_agree(array, tmp_path):
    Image.fromarray(array).save(tmp_path / "im.png")
    chw = torch.from_numpy(array).permute(2, 0, 1)
    for image in (tmp_path / "im.png", str(tmp_path / "im.png"), Image.fromarray(array), array, chw, chw[None]):
        batch = to_batch(image)
        assert batch.dtype == torch.uint8 and torch.equal(batch, chw[None])
        assert torch.equal(to_tensor(image), chw[None].float() / 255.0)


def test_mixed_list(array):
    as_float = torch.from_numpy(array).permute(2, 0, 1).float() / 255.0
    batch = to_batch([array, as_float])
    assert batch.dtype == torch.float32 and torch.equal(batch[0], batch[1])
    assert to_batch([array, array]).dtype == torch.uint8


def test_uint8_and_float_calibrate_alike(array):
    model = Calibrator(build_network(CONFIG), CONFIG, "cpu")
    a = model.predict_rays(array)["rays"]
    b = model.predict_rays(to_tensor(array))["rays"]
    assert np.array_equal(a, b)


def test_default_dtype():
    assert default_dtype("cuda") == default_dtype("cuda:1") == torch.float16
    assert default_dtype("cpu") == torch.float32
