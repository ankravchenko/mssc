from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mssc import COARSE_GRAINING_METHODS, MSSCResult, calculate_mssc

TEST_IMAGE = Path(__file__).resolve().parent / "fixtures" / "test.jpg"


def _make_grayscale_pattern(size: int = 64) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    pattern = (
        0.5
        + 0.25 * np.sin(2.0 * np.pi * x / 8.0)
        + 0.15 * np.cos(2.0 * np.pi * y / 16.0)
        + 0.1 * np.sin(2.0 * np.pi * (x + y) / 4.0)
    )
    return np.clip(pattern, 0.0, 1.0)


def _make_rgb_pattern(size: int = 64) -> np.ndarray:
    y, x = np.mgrid[0:size, 0:size]
    r = 0.5 + 0.4 * np.sin(2.0 * np.pi * x / 8.0)
    g = 0.5 + 0.4 * np.cos(2.0 * np.pi * y / 16.0)
    b = 0.5 + 0.3 * np.sin(2.0 * np.pi * (x + y) / 6.0)
    return np.clip(np.stack([r, g, b], axis=-1), 0.0, 1.0)


@pytest.mark.parametrize("method", COARSE_GRAINING_METHODS)
def test_grayscale_all_methods(method: str) -> None:
    img = _make_grayscale_pattern(64)
    res = calculate_mssc(img, method=method)

    assert isinstance(res, MSSCResult)
    assert res.method == method
    assert res.is_color is False
    assert res.num_channels == 1
    assert np.isfinite(res.complexity)
    assert res.complexity > 0.0
    assert res.partial_complexities.ndim == 1
    assert res.partial_complexities.size >= 1
    assert np.all(np.isfinite(res.partial_complexities))
    assert np.all(res.partial_complexities >= 0.0)


@pytest.mark.parametrize("method", COARSE_GRAINING_METHODS)
def test_color_channel_averaging(method: str) -> None:
    rgb = _make_rgb_pattern(64)
    res_rgb = calculate_mssc(rgb, method=method)

    assert res_rgb.is_color is True
    assert res_rgb.num_channels == 3
    assert len(res_rgb.channel_complexities) == 3

    per_channel = [calculate_mssc(rgb[..., c], method=method) for c in range(3)]
    expected_total = float(np.mean([r.complexity for r in per_channel]))
    expected_partials = np.mean([r.partial_complexities for r in per_channel], axis=0)

    assert np.isclose(res_rgb.complexity, expected_total, rtol=1e-12, atol=1e-12)
    assert np.allclose(res_rgb.partial_complexities, expected_partials, rtol=1e-12, atol=1e-12)
    for c in range(3):
        assert np.isclose(res_rgb.channel_complexities[c], per_channel[c].complexity)


@pytest.mark.parametrize("method", COARSE_GRAINING_METHODS)
def test_constant_image_zero_complexity(method: str) -> None:
    const = np.full((32, 32), 0.5, dtype=np.float64)
    res = calculate_mssc(const, method=method)
    assert np.isclose(res.complexity, 0.0, atol=1e-10)
    assert np.allclose(res.partial_complexities, 0.0, atol=1e-10)


@pytest.mark.parametrize("method", COARSE_GRAINING_METHODS)
def test_zero_channel_in_rgb_no_nan(method: str) -> None:
    rgb = _make_rgb_pattern(32)
    rgb[..., 2] = 0.0
    res = calculate_mssc(rgb, method=method)
    assert np.isfinite(res.complexity)
    assert np.all(np.isfinite(res.partial_complexities))
    assert np.isclose(res.channel_complexities[2], 0.0, atol=1e-12)


def test_block_averaging_matches_haar_and_lifting() -> None:
    img = _make_grayscale_pattern(64)
    res_block = calculate_mssc(img, method="block_averaging")
    res_lift = calculate_mssc(img, method="nearest_neighbor_lifting")
    res_haar = calculate_mssc(img, method="haar_detail")

    assert np.allclose(res_block.partial_complexities, res_lift.partial_complexities, rtol=1e-12, atol=1e-12)
    assert np.allclose(res_block.partial_complexities, res_haar.partial_complexities, rtol=1e-12, atol=1e-12)
    assert res_haar.details["haar_channel_energies"].shape == (6, 3)


def test_local_orientation_coherence_decomposition() -> None:
    img = _make_grayscale_pattern(64)
    res = calculate_mssc(img, method="local_orientation_coherence")

    jstruct = res.details["jstruct"]
    jnested = res.details["jnested"]
    jhetero = res.details["jhetero"]

    assert np.isclose(res.complexity, jstruct, rtol=1e-12, atol=1e-12)
    assert np.isclose(jstruct, jnested + jhetero, rtol=1e-12, atol=1e-12)
    assert jhetero >= -1e-12

    res_nested = calculate_mssc(img, method="jnested")
    assert res_nested.method == "local_orientation_coherence"
    assert np.isclose(res_nested.complexity, jnested, rtol=1e-12, atol=1e-12)


def test_method_aliases_and_invalid_method() -> None:
    img = _make_grayscale_pattern(32)
    assert calculate_mssc(img, method="2x2").method == "block_averaging"
    assert calculate_mssc(img, method="nn_lifting").method == "nearest_neighbor_lifting"
    assert calculate_mssc(img, method="blur").method == "gaussian_blur"
    assert calculate_mssc(img, method="fft").method == "fourier_transform"
    assert calculate_mssc(img, method="haar").method == "haar_detail"
    assert calculate_mssc(img, method="coherence").method == "local_orientation_coherence"

    with pytest.raises(ValueError, match="Unknown coarse-graining method"):
        calculate_mssc(img, method="nonexistent_method")


def test_pil_rgba_and_nonsquare_inputs() -> None:
    rng = np.random.default_rng(42)
    rgba = (rng.random((48, 60, 4)) * 255).astype(np.uint8)
    pil_rgba = Image.fromarray(rgba, mode="RGBA")
    pil_gray = Image.fromarray(rgba[..., 0], mode="L")

    for method in COARSE_GRAINING_METHODS:
        res_color = calculate_mssc(pil_rgba, method=method)
        assert res_color.is_color is True
        assert res_color.num_channels == 3
        assert np.isfinite(res_color.complexity)

        res_gray = calculate_mssc(pil_gray, method=method)
        assert res_gray.is_color is False
        assert res_gray.num_channels == 1
        assert np.isfinite(res_gray.complexity)


@pytest.mark.skipif(not TEST_IMAGE.exists(), reason="test.jpg not present")
@pytest.mark.parametrize("method", COARSE_GRAINING_METHODS)
def test_real_image_file(method: str) -> None:
    res = calculate_mssc(TEST_IMAGE, method=method, size=128)
    assert res.is_color is True
    assert res.num_channels == 3
    assert np.isfinite(res.complexity)
    assert res.complexity > 0.0

    res_gray = calculate_mssc(TEST_IMAGE, method=method, mode="grayscale", size=128)
    assert res_gray.is_color is False
    assert res_gray.num_channels == 1
    assert np.isfinite(res_gray.complexity)
