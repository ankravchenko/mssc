from __future__ import annotations

import numpy as np


def validate_square_channel(channel: np.ndarray) -> np.ndarray:
    """Validate and return a 2D square float64 channel array."""
    arr = np.asarray(channel, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D channel array, got shape {arr.shape}")
    if arr.shape[0] != arr.shape[1]:
        raise ValueError(f"Channel must be square, got shape {arr.shape}")
    return arr


def max_steps(size: int, block_size: int = 2) -> int:
    """Return the maximum number of consecutive block-averaging steps for *size*."""
    if block_size <= 1:
        raise ValueError("block_size must be larger than 1")
    n = 0
    while size % block_size == 0 and size >= block_size:
        size //= block_size
        n += 1
    return n


def block_coarse_grain(channel: np.ndarray, block_size: int = 2) -> np.ndarray:
    """Coarse-grain a 2D square array by non-overlapping ``block_size x block_size`` averaging."""
    arr = validate_square_channel(channel)
    size = arr.shape[0]
    if size % block_size != 0:
        raise ValueError(
            f"Channel size {size} is not divisible by block_size={block_size}"
        )
    n = size // block_size
    blocks = arr.reshape(n, block_size, n, block_size)
    return blocks.mean(axis=(1, 3))


def upscale_nearest(channel: np.ndarray, factor: int = 2) -> np.ndarray:
    """Lift a 2D array to a finer grid by nearest-neighbor repetition."""
    arr = np.asarray(channel, dtype=np.float64)
    if arr.ndim not in (2, 3):
        raise ValueError(f"Expected 2D or 3D array, got shape {arr.shape}")
    if factor <= 0:
        raise ValueError("factor must be positive")
    out = np.repeat(arr, factor, axis=0)
    out = np.repeat(out, factor, axis=1)
    return out
