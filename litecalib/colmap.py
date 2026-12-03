"""Fitted cameras as COLMAP cameras: the exact COLMAP model for each `cam_id`, its parameters, `pycolmap.Camera`
objects (pycolmap is imported only there: ``pip install "litecalib[colmap]"``) and COLMAP's ``cameras.txt``.

COLMAP and AnyCalib share the pixel convention (the top-left pixel's center is at (0.5, 0.5)), so the parameters
carry over without a shift. Every conversion is exact; a model that cannot represent a fit raises `ValueError`.
COLMAP's perspective models unproject only rays less than 90 degrees off the optical axis, so with a field of view
over 180 degrees (``kb``, ``ucm``, ``division``) COLMAP rejects the outermost pixels."""

from pathlib import Path

import numpy as np

from litecalib import geometry

# COLMAP model -> (focal lengths, LiteCalib family, extra parameters after f / fx, fy and cx, cy: the index of a
# LiteCalib distortion coefficient, or None for a zero). "ucm" -> EUCM is converted separately.
MODELS = {
    "SIMPLE_PINHOLE": (1, "pinhole", ()),
    "PINHOLE": (2, "pinhole", ()),
    "SIMPLE_RADIAL": (1, "radial", (0,)),
    "RADIAL": (1, "radial", (0, 1)),
    "OPENCV": (2, "radial", (0, 1, None, None)),
    "FULL_OPENCV": (2, "radial", (0, 1, None, None, 2, None, None, None)),
    "SIMPLE_RADIAL_FISHEYE": (1, "kb", (0,)),
    "RADIAL_FISHEYE": (1, "kb", (0, 1)),
    "OPENCV_FISHEYE": (2, "kb", (0, 1, 2, 3)),
    "SIMPLE_DIVISION": (1, "division", (0,)),
    "DIVISION": (2, "division", (0,)),
    "EUCM": (2, "ucm", ()),
}
# The models for each family in order of preference: the first exact one is the default.
PREFERENCE = {
    "pinhole": ("SIMPLE_PINHOLE", "PINHOLE"),
    "radial": ("SIMPLE_RADIAL", "RADIAL", "OPENCV", "FULL_OPENCV"),
    "kb": ("SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE", "OPENCV_FISHEYE"),
    "division": ("SIMPLE_DIVISION", "DIVISION"),
    "ucm": ("EUCM",),
}
# The largest relative fx / fy difference a square_pixels camera may have: mapping a one-focal fit back to the
# original image changes it by about 1 / crop size (well under 1%).
MAX_FOCAL_MISMATCH = 1e-2
# pycolmap releases that added a model (the others are in every pycolmap 3.x / 4.x).
MIN_PYCOLMAP = {"SIMPLE_DIVISION": "4.0", "DIVISION": "4.0", "EUCM": "4.1"}


def _represents(model: str, name: str, nk: int, square_pixels: bool) -> str | None:
    """Why COLMAP's `model` cannot represent a ``name`` camera with `nk` coefficients, or None if it can."""
    n_focal, family, extra = MODELS[model]
    # a pinhole is a radial or division camera without distortion (not a Kannala-Brandt one: that is equidistant)
    if family != name and not (name == "pinhole" and family in ("radial", "division")):
        return f"{model} is a {family} model"
    if n_focal == 1 and not square_pixels:
        return f"{model} has one focal length and the camera was fitted with two (square_pixels=False)"
    if nk > sum(j is not None for j in extra) and family != "ucm":
        return f"{model} has fewer than {nk} distortion coefficients"
    return None


def colmap_params(cam_id: str, intrinsics, square_pixels: bool = False,
                  model: str | None = None) -> tuple[str, list[float]]:
    """``(model, params)``: the COLMAP model and parameter list of one fitted camera.

    Args:
        cam_id: the fitted camera model, e.g. ``"radial:1"``.
        intrinsics: (D,) ``fx, fy, cx, cy`` followed by the distortion coefficients.
        square_pixels: whether the fit had one focal length; then the one-focal models (``SIMPLE_RADIAL``, ...) are
            used, with ``f`` the mean of ``fx`` and ``fy`` (they differ by the fraction of a pixel that mapping the
            fit back to the original image adds).
        model: a COLMAP model name to use instead of the default, the first exact one of `PREFERENCE`; it must
            represent the camera exactly (e.g. ``OPENCV`` for ``radial:1``, with ``k2 = p1 = p2 = 0``).
    """
    name, _ = geometry.parse_cam_id(cam_id)
    if cam_id.startswith("simple_"):
        raise ValueError(f"{cam_id!r}: use the two-focal model with square_pixels")
    if name not in PREFERENCE:
        raise ValueError(f"{cam_id!r} has no COLMAP export (supported: {', '.join(PREFERENCE)})")
    p = [float(v) for v in np.asarray(intrinsics, dtype=np.float64).reshape(-1)]
    k = p[4:]
    nk = len(k)
    if model is None:
        exact = [m for m in PREFERENCE[name] if _represents(m, name, nk, square_pixels) is None]
        if not exact:
            raise ValueError(f"{cam_id!r} has no COLMAP equivalent: COLMAP's {name} models "
                             f"({', '.join(PREFERENCE[name])}) have fewer coefficients; refit the rays with another "
                             "camera model, e.g. calibrator.fit(pred, 'kb:4')")
        model = exact[0]
    model = model.upper()
    if model not in MODELS:
        raise ValueError(f"unknown COLMAP model {model!r}: one of {', '.join(MODELS)}")
    why = _represents(model, name, nk, square_pixels)
    if why is not None:
        raise ValueError(f"{cam_id!r} cannot be written exactly as COLMAP's {model}: {why}")
    fx, fy, cx, cy = p[:4]
    if square_pixels and abs(fx - fy) > MAX_FOCAL_MISMATCH * 0.5 * (fx + fy):
        raise ValueError(f"square_pixels with fx = {fx:g} and fy = {fy:g}: one focal length cannot represent them")
    if name == "ucm":
        # UCM projects f X / (xi |X| + Z); dividing by 1 + xi gives EUCM's X / (alpha |X| + (1 - alpha) Z), beta = 1
        xi = k[0]
        if xi < 0:
            raise ValueError(f"ucm with xi = {xi:g} < 0 has no EUCM equivalent (EUCM needs 0 <= alpha <= 1)")
        return model, [fx / (1 + xi), fy / (1 + xi), cx, cy, xi / (1 + xi), 1.0]
    n_focal, _, extra = MODELS[model]
    focal = [0.5 * (fx + fy)] if n_focal == 1 else [fx, fy]
    return model, focal + [cx, cy] + [k[j] if j is not None and j < nk else 0.0 for j in extra]


def pycolmap_camera(cam_id: str, intrinsics, image_size: tuple[int, int], square_pixels: bool = False,
                    model: str | None = None, camera_id: int = 1, prior_focal_length: bool = True):
    """A `pycolmap.Camera` of one fitted camera (see `colmap_params`) for images of `image_size` (h, w), with
    COLMAP's ``has_prior_focal_length`` set to `prior_focal_length`."""
    try:
        import pycolmap
    except ImportError as e:
        raise ImportError('COLMAP export needs pycolmap: pip install "litecalib[colmap]"') from e
    model, params = colmap_params(cam_id, intrinsics, square_pixels, model)
    if not hasattr(pycolmap.CameraModelId, model):
        raise ImportError(f"COLMAP's {model} needs pycolmap >= {MIN_PYCOLMAP.get(model, '4.1')}, "
                          f"found {pycolmap.__version__}")
    h, w = image_size
    camera = pycolmap.Camera(model=model, width=w, height=h, params=params, camera_id=camera_id)
    camera.has_prior_focal_length = prior_focal_length
    return camera


def write_cameras_txt(path: str | Path, cameras: list[tuple[int, str, int, int, list[float]]]) -> None:
    """Write COLMAP's ``cameras.txt``: one ``(camera_id, model, width, height, params)`` per camera."""
    lines = ["# Camera list with one line of data per camera:",
             "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
             f"# Number of cameras: {len(cameras)}"]
    lines += [" ".join([str(i), model, str(w), str(h)] + [repr(float(v)) for v in params])
              for i, model, w, h, params in cameras]
    Path(path).write_text("\n".join(lines) + "\n")
