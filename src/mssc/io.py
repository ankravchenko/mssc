from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image
from scipy.ndimage import zoom

ImageInput = str | Path | Image.Image | np.ndarray

if hasattr(Image, "Resampling"):
    _BICUBIC = Image.Resampling.BICUBIC
else:
    _BICUBIC = Image.BICUBIC

_GRAYSCALE_PIL_MODES = {"1", "L", "LA", "I", "I;16", "F"}


def is_power_of_two(n: int) -> bool:
    """Return True if *n* is a positive power of two."""
    return n > 0 and (n & (n - 1)) == 0


def nearest_power_of_two(n: int) -> int:
    """Return the power of two closest to positive integer *n*."""
    if n <= 0:
        raise ValueError("n must be positive")
    lower = 2 ** int(np.floor(np.log2(n)))
    upper = 2 ** int(np.ceil(np.log2(n)))
    if abs(n - lower) <= abs(upper - n):
        return lower
    return upper


def auto_square_size(height: int, width: int) -> int:
    """Choose a power-of-two target square size from the larger dimension."""
    return nearest_power_of_two(max(height, width))


def rgb_to_grayscale(rgb: np.ndarray) -> np.ndarray:
    """Convert an ``(H, W, 3)`` RGB array to ``(H, W)`` grayscale."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim == 2:
        return arr
    if arr.ndim == 3 and arr.shape[-1] >= 3:
        return np.dot(arr[..., :3], [0.2989, 0.5870, 0.1140])
    raise ValueError(f"Expected 2D or 3D RGB array, got shape {arr.shape}")


def _resize_array(arr: np.ndarray, target_size: int) -> np.ndarray:
    """Resize a 2D ``(H, W)`` or 3D ``(H, W, C)`` float array to ``(target_size, target_size[, C])``."""
    h, w = arr.shape[:2]
    if h == target_size and w == target_size:
        return arr

    zoom_h = target_size / h
    zoom_w = target_size / w
    if arr.ndim == 2:
        return np.asarray(zoom(arr, (zoom_h, zoom_w), order=3), dtype=np.float64)
    return np.asarray(zoom(arr, (zoom_h, zoom_w, 1.0), order=3), dtype=np.float64)


def _pil_is_grayscale(img: Image.Image) -> bool:
    if img.mode in _GRAYSCALE_PIL_MODES:
        return True
    if img.mode == "P":
        rgb = img.convert("RGB")
        arr = np.asarray(rgb)
        return bool(np.array_equal(arr[..., 0], arr[..., 1]) and np.array_equal(arr[..., 1], arr[..., 2]))
    return False


def load_image(
    image: ImageInput,
    *,
    mode: Literal["auto", "grayscale", "rgb"] = "auto",
    size: int | Literal["auto"] | None = "auto",
    value_range: Literal["0_1", "minus1_1"] | None = None,
    require_power_of_two: bool = False,
) -> np.ndarray:
    """Load and preprocess an image from a file path, PIL Image, or NumPy array.

    Parameters
    ----------
    image:
        File path, ``PIL.Image.Image``, or ``np.ndarray`` with shape
        ``(H, W)``, ``(H, W, 1)``, ``(H, W, 3)``, or ``(H, W, 4)``.
    mode:
        - ``"auto"``: preserve grayscale vs. color from the input.
        - ``"grayscale"``: convert to a 2D ``(H, W)`` array.
        - ``"rgb"``: ensure a 3D ``(H, W, 3)`` array.
    size:
        - ``"auto"``: if *require_power_of_two* is True and the image is not
          already a square power of two, resize to the nearest power-of-two
          square; otherwise leave as-is.
        - ``int``: resize to ``(size, size)``.
        - ``None``: never resize.
    value_range:
        - ``None``: integer / PIL / file inputs are scaled to ``[0, 1]``;
          floating-point NumPy arrays are kept in their existing range.
        - ``"0_1"``: scale integer / PIL inputs to ``[0, 1]`` (float arrays
          left unchanged if already float).
        - ``"minus1_1"``: map ``[0, 1]`` values to ``[-1, 1]``.
    require_power_of_two:
        If True, ensure the returned array is a square with power-of-two side
        length (resizing when ``size="auto"``, or raising ``ValueError`` when
        ``size=None``).

    Returns
    -------
    np.ndarray
        Float64 array with shape ``(H, W)`` for grayscale or ``(H, W, 3)``
        for color images.
    """
    if mode not in {"auto", "grayscale", "rgb"}:
        raise ValueError("mode must be 'auto', 'grayscale', or 'rgb'")
    if value_range not in {None, "0_1", "minus1_1"}:
        raise ValueError("value_range must be None, '0_1', or 'minus1_1'")

    from_pil = False
    pil_img: Image.Image | None = None

    if isinstance(image, (str, Path)):
        with Image.open(image) as opened:
            opened.load()
            pil_img = opened.copy()
        from_pil = True
    elif isinstance(image, Image.Image):
        pil_img = image
        from_pil = True

    if from_pil and pil_img is not None:
        if mode == "grayscale" or (mode == "auto" and _pil_is_grayscale(pil_img)):
            pil_img = pil_img.convert("L")
        else:
            pil_img = pil_img.convert("RGB")

        width, height = pil_img.size
        target_size: int | None = None
        if isinstance(size, int):
            if size <= 0:
                raise ValueError("size must be positive")
            target_size = size
        elif size == "auto":
            if require_power_of_two and not (width == height and is_power_of_two(width)):
                target_size = auto_square_size(height, width)
        elif size is None:
            pass
        else:
            raise ValueError("size must be 'auto', a positive integer, or None")

        if target_size is not None and (width != target_size or height != target_size):
            pil_img = pil_img.resize((target_size, target_size), resample=_BICUBIC)

        arr = np.asarray(pil_img, dtype=np.float64) / 255.0
        if value_range == "minus1_1":
            arr = 2.0 * arr - 1.0
    else:
        if not isinstance(image, np.ndarray):
            raise TypeError(
                "image must be a file path, PIL.Image.Image, or numpy.ndarray"
            )
        raw = image
        if raw.ndim == 3 and raw.shape[-1] == 1:
            raw = raw[..., 0]
        elif raw.ndim == 3 and raw.shape[-1] == 4:
            raw = raw[..., :3]
        elif raw.ndim not in (2, 3):
            raise ValueError(
                f"Expected 2D or 3D image array, got shape {raw.shape}"
            )

        if np.issubdtype(raw.dtype, np.integer):
            info = np.iinfo(raw.dtype)
            arr = raw.astype(np.float64) / float(info.max)
            if value_range == "minus1_1":
                arr = 2.0 * arr - 1.0
        elif raw.dtype == np.bool_:
            arr = raw.astype(np.float64)
            if value_range == "minus1_1":
                arr = 2.0 * arr - 1.0
        else:
            arr = np.asarray(raw, dtype=np.float64)
            if value_range == "minus1_1" and arr.size > 0 and arr.min() >= 0.0 and arr.max() <= 1.0:
                arr = 2.0 * arr - 1.0

        if mode == "grayscale" and arr.ndim == 3:
            arr = rgb_to_grayscale(arr)
        elif mode == "rgb" and arr.ndim == 2:
            arr = np.stack([arr, arr, arr], axis=-1)

        h, w = arr.shape[:2]
        if isinstance(size, int):
            if size <= 0:
                raise ValueError("size must be positive")
            arr = _resize_array(arr, size)
        elif size == "auto":
            if require_power_of_two and not (h == w and is_power_of_two(h)):
                arr = _resize_array(arr, auto_square_size(h, w))
        elif size is None:
            pass
        else:
            raise ValueError("size must be 'auto', a positive integer, or None")

    if require_power_of_two:
        h, w = arr.shape[:2]
        if h != w or not is_power_of_two(h):
            raise ValueError(
                f"This method requires a square power-of-two image, got shape {arr.shape}. "
                "Use size='auto' or pass an explicit power-of-two integer size."
            )

    return arr
