"""LiteCalib: lightweight single-image camera calibration from a sparse FoV field."""

from pathlib import Path

import torch

from litecalib.hub import MODELS
from litecalib.predictor import Calibration, Calibrator

__version__ = "0.2.1"
__all__ = ["Calibration", "Calibrator", "MODELS", "load", "__version__"]


def load(name: str = "litecalib_vitl", device: str | None = None, dtype: torch.dtype | None = None) -> Calibrator:
    """A released model by name (`MODELS`), a Hugging Face repository id (``org/name``) or a local checkpoint
    (a released model's directory or ``.safetensors``, or a training ``.pt``), ready to `calibrate`.
    `dtype`: the network's precision (default: ``torch.float16`` on CUDA, ``torch.float32`` on other devices)."""
    if Path(name).expanduser().exists():
        return Calibrator.from_checkpoint(name, device, dtype)
    return Calibrator.from_pretrained(name, device, dtype)
