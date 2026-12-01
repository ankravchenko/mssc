from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mssc import (
    COARSE_GRAINING_METHODS,
    MSSCResult,
    TINY_EXPLORER_FOV_HORIZONTAL_DEG,
    TINY_EXPLORER_FOV_VERTICAL_DEG,
    apply_infant_color_vision,
    calculate_mssc,
    infant_acuity_cpd,
    infant_color_gains,
    resolve_fov_degrees,
)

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


def test_infant_acuity_and_color_curves() -> None:
    ages = [0.0, 4.0, 8.0, 13.0, 26.0, 52.0]
    beh = [infant_acuity_cpd(w, "behavioral") for w in ages]
    vep = [infant_acuity_cpd(w, "vep") for w in ages]

    assert all(b1 < b2 for b1, b2 in zip(beh, beh[1:]))
    assert all(v1 < v2 for v1, v2 in zip(vep, vep[1:]))
    assert all(v >= b for v, b in zip(vep, beh))

    # Red-green matures before blue-yellow
    rg_8, by_8 = infant_color_gains(8.0)
    assert rg_8 > by_8 > 0.0
    assert infant_color_gains(0.0) == (0.0, 0.0)
    assert infant_color_gains(52.0) == (1.0, 1.0)

    # Color vision transform: achromatic at birth, identity at 52+ weeks
    rgb = _make_rgb_pattern(32)
    newborn_rgb, _ = apply_infant_color_vision(rgb, age_weeks=0.0)
    assert np.allclose(newborn_rgb[..., 0], newborn_rgb[..., 1], atol=1e-12)
    assert np.allclose(newborn_rgb[..., 1], newborn_rgb[..., 2], atol=1e-12)

    adult_rgb, _ = apply_infant_color_vision(rgb, age_weeks=52.0)
    assert np.allclose(adult_rgb, rgb, atol=1e-12)


def test_resolve_fov_defaults_and_aspect_ratio() -> None:
    assert resolve_fov_degrees((160, 90)) == (
        TINY_EXPLORER_FOV_VERTICAL_DEG,
        TINY_EXPLORER_FOV_HORIZONTAL_DEG,
    )
    fov_v, fov_h = resolve_fov_degrees((160, 90), fov_vertical_deg=None, fov_horizontal_deg=90.0)
    assert np.isclose(fov_h, 90.0)
    assert np.isclose(fov_v, 160.0)


def test_infant_vision_requires_age() -> None:
    img = _make_grayscale_pattern(64)
    with pytest.raises(ValueError, match="infant_age_weeks"):
        calculate_mssc(img, method="fourier_transform", infant_vision=True)


@pytest.mark.parametrize("method", ["fourier_transform", "gaussian_blur"])
def test_infant_vision_trajectory_increases_with_age(method: str) -> None:
    # Portrait 9:16 synthetic image matching TinyExplorer geometry
    rng = np.random.default_rng(7)
    img = rng.random((160, 90, 3))

    res_newborn = calculate_mssc(
        img,
        method=method,
        size=None,
        infant_vision=True,
        infant_age_weeks=1.0,
        acuity_model="behavioral",
    )
    res_3mo = calculate_mssc(
        img,
        method=method,
        size=None,
        infant_vision=True,
        infant_age_weeks=13.0,
        acuity_model="behavioral",
    )
    res_12mo = calculate_mssc(
        img,
        method=method,
        size=None,
        infant_vision=True,
        infant_age_weeks=52.0,
        acuity_model="behavioral",
    )

    assert res_newborn.details["infant_vision"]["fov_vertical_deg"] == 116.0
    assert res_newborn.details["infant_vision"]["fov_horizontal_deg"] == 80.0
    assert res_newborn.complexity <= res_3mo.complexity <= res_12mo.complexity
    assert res_newborn.complexity < res_12mo.complexity


@pytest.mark.parametrize("method", COARSE_GRAINING_METHODS)
def test_infant_vision_all_methods(method: str) -> None:
    rgb = _make_rgb_pattern(64)
    res = calculate_mssc(
        rgb,
        method=method,
        infant_vision=True,
        infant_age_weeks=12.0,
        acuity_model="vep",
    )
    assert np.isfinite(res.complexity)
    assert res.complexity >= 0.0
    assert "infant_vision" in res.details
    assert res.details["infant_vision"]["acuity_model"] == "vep"
