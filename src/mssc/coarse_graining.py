from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import numpy as np
from scipy.ndimage import gaussian_filter

from .blocks import block_coarse_grain, max_steps, upscale_nearest, validate_square_channel
from .infant_vision import (
    acuity_to_gaussian_sigma_deg,
    scale_inclusion_weights_ascending_sigma,
    scale_inclusion_weights_descending,
)
from .orientation import (
    haar_channel_energy,
    haar_channel_energy_map,
    haar_detail_vectors,
    heterogeneous_complexity_profile_from_weights,
    local_orientation_coherence_from_h,
    local_orientation_coherence_map_from_h,
    local_scale_orientation_weights,
    nested_complexity_profile_from_weights,
    orientation_entropy_from_h,
    structural_complexity_profile_from_weights,
)

COARSE_GRAINING_METHODS: tuple[str, ...] = (
    "block_averaging",
    "nearest_neighbor_lifting",
    "gaussian_blur",
    "fourier_transform",
    "haar_detail",
    "local_orientation_coherence",
)

METHOD_ALIASES: dict[str, str] = {
    # 1. 2x2 non-overlapping block averaging
    "block_averaging": "block_averaging",
    "block_avg": "block_averaging",
    "block": "block_averaging",
    "2x2": "block_averaging",
    # 2. nearest-neighbor lifting back to the finer grid
    "nearest_neighbor_lifting": "nearest_neighbor_lifting",
    "nn_lifting": "nearest_neighbor_lifting",
    "lifting": "nearest_neighbor_lifting",
    "nearest_neighbor": "nearest_neighbor_lifting",
    # 3. gaussian blur
    "gaussian_blur": "gaussian_blur",
    "gaussian": "gaussian_blur",
    "blur": "gaussian_blur",
    # 4. fourier transform
    "fourier_transform": "fourier_transform",
    "fourier": "fourier_transform",
    "fft": "fourier_transform",
    # 5. Haar-like local detail channels
    "haar_detail": "haar_detail",
    "haar": "haar_detail",
    "haar_channels": "haar_detail",
    # 6. local orientation coherence
    "local_orientation_coherence": "local_orientation_coherence",
    "orientation_coherence": "local_orientation_coherence",
    "coherence": "local_orientation_coherence",
    "jstruct": "local_orientation_coherence",
    "jnested": "local_orientation_coherence",
}

POWER_OF_TWO_METHODS: frozenset[str] = frozenset(
    {
        "block_averaging",
        "nearest_neighbor_lifting",
        "haar_detail",
        "local_orientation_coherence",
    }
)


def resolve_method_name(method: str) -> str:
    """Normalize a method name or alias to its canonical name."""
    key = method.strip().lower().replace("-", "_").replace(" ", "_")
    if key not in METHOD_ALIASES:
        valid = ", ".join(COARSE_GRAINING_METHODS)
        raise ValueError(f"Unknown coarse-graining method {method!r}. Valid methods: {valid}")
    return METHOD_ALIASES[key]


@dataclass
class ChannelMSSCResult:
    """MSSC result for a single 2D image channel."""

    complexity: float
    partial_complexities: np.ndarray
    details: dict[str, Any] = field(default_factory=dict)


def _pair_partial_complexity(
    prev: np.ndarray,
    curr: np.ndarray,
    metric: Literal["detail_energy", "overlap"],
) -> float:
    if metric == "detail_energy":
        diff = prev - curr
        return float(0.5 * np.mean(diff * diff))
    if metric == "overlap":
        overlap_curr_prev = float(np.einsum("ij,ij", curr, prev))
        overlap_prev_prev = float(np.einsum("ij,ij", prev, prev))
        return float(abs(overlap_curr_prev - overlap_prev_prev))
    raise ValueError("metric must be 'detail_energy' or 'overlap'")


def _sum_profile(
    profile: np.ndarray,
    skip_first: bool,
    scale_weights: np.ndarray | None = None,
) -> float:
    weighted = profile if scale_weights is None else (profile * scale_weights)
    if skip_first:
        return float(weighted[1:].sum()) if weighted.size > 1 else 0.0
    return float(weighted.sum())


def _block_scale_weights(
    image_size: int,
    block_size: int,
    n_steps: int,
    infant_acuity_cpd: float | None,
    fov_deg: tuple[float, float] | None,
) -> tuple[np.ndarray | None, dict[str, Any]]:
    if infant_acuity_cpd is None:
        return None, {}
    if fov_deg is None:
        raise ValueError("fov_deg must be provided when infant_acuity_cpd is set")
    fov_v, fov_h = fov_deg
    eff_fov = float(np.sqrt(fov_v * fov_h))
    ppd = image_size / eff_fov
    nyquist_cpd = ppd / 2.0
    scale_cpds = np.array(
        [ppd / (2.0 * (block_size ** (k + 1))) for k in range(n_steps)],
        dtype=np.float64,
    )
    weights = scale_inclusion_weights_descending(
        scale_cpds,
        infant_acuity_cpd,
        nyquist_cpd=nyquist_cpd,
    )
    return weights, {
        "scale_cpds": scale_cpds,
        "infant_scale_weights": weights,
        "infant_acuity_cpd": float(infant_acuity_cpd),
    }


def mssc_block_averaging(
    channel: np.ndarray,
    *,
    block_size: int = 2,
    n_steps: int | None = None,
    skip_first: bool = False,
    infant_acuity_cpd: float | None = None,
    fov_deg: tuple[float, float] | None = None,
) -> ChannelMSSCResult:
    """1. MSSC via iterative 2x2 non-overlapping block averaging."""
    current = validate_square_channel(channel)
    original_size = current.shape[0]
    max_n = max_steps(original_size, block_size=block_size)
    if n_steps is None:
        n_steps = max_n
    if n_steps <= 0 or n_steps > max_n:
        raise ValueError(
            f"n_steps={n_steps} is out of range [1, {max_n}] for size {original_size}"
        )

    profile = np.empty(n_steps, dtype=np.float64)
    for k in range(n_steps):
        coarse = block_coarse_grain(current, block_size=block_size)
        upscaled = upscale_nearest(coarse, factor=block_size)
        diff = current - upscaled
        profile[k] = float(0.5 * np.mean(diff * diff))
        current = coarse

    scale_weights, infant_details = _block_scale_weights(
        original_size, block_size, n_steps, infant_acuity_cpd, fov_deg
    )
    details: dict[str, Any] = {"block_size": block_size, "n_steps": n_steps}
    details.update(infant_details)

    return ChannelMSSCResult(
        complexity=_sum_profile(profile, skip_first, scale_weights),
        partial_complexities=profile,
        details=details,
    )


def mssc_nearest_neighbor_lifting(
    channel: np.ndarray,
    *,
    block_size: int = 2,
    n_steps: int | None = None,
    skip_first: bool = False,
    metric: Literal["detail_energy", "overlap"] = "detail_energy",
    normalize_l2: bool = False,
    infant_acuity_cpd: float | None = None,
    fov_deg: tuple[float, float] | None = None,
) -> ChannelMSSCResult:
    """2. MSSC via 2x2 block coarse-graining with nearest-neighbor lifting back to the finer grid."""
    base = validate_square_channel(channel)
    original_size = base.shape[0]
    max_n = max_steps(original_size, block_size=block_size)
    if n_steps is None:
        n_steps = max_n
    if n_steps <= 0 or n_steps > max_n:
        raise ValueError(
            f"n_steps={n_steps} is out of range [1, {max_n}] for size {original_size}"
        )

    scale_weights, infant_details = _block_scale_weights(
        original_size, block_size, n_steps, infant_acuity_cpd, fov_deg
    )
    details: dict[str, Any] = {"block_size": block_size, "n_steps": n_steps, "metric": metric}
    details.update(infant_details)

    if normalize_l2:
        norm = float(np.sqrt(np.einsum("ij,ij", base, base)))
        if norm <= 1e-15:
            zeros = np.zeros(n_steps, dtype=np.float64)
            return ChannelMSSCResult(
                complexity=0.0,
                partial_complexities=zeros,
                details=details,
            )
        base = base / norm

    current = base
    prev_lifted = base
    profile = np.empty(n_steps, dtype=np.float64)

    for k in range(n_steps):
        coarse = block_coarse_grain(current, block_size=block_size)
        lifted = upscale_nearest(coarse, factor=block_size ** (k + 1))
        profile[k] = _pair_partial_complexity(prev_lifted, lifted, metric=metric)
        prev_lifted = lifted
        current = coarse

    return ChannelMSSCResult(
        complexity=_sum_profile(profile, skip_first, scale_weights),
        partial_complexities=profile,
        details=details,
    )


def mssc_gaussian_blur(
    channel: np.ndarray,
    *,
    n_steps: int | None = None,
    sigmas: Sequence[float] | None = None,
    sigma_min: float = 1.0,
    sigma_max: float | None = None,
    skip_first: bool = False,
    metric: Literal["overlap", "detail_energy"] = "overlap",
    normalize_l2: bool = True,
    border_mode: str = "reflect",
    infant_acuity_cpd: float | None = None,
    fov_deg: tuple[float, float] | None = None,
) -> ChannelMSSCResult:
    """3. MSSC via multi-scale Gaussian blur coarse-graining."""
    arr = np.asarray(channel, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D channel array, got shape {arr.shape}")

    nrows, ncols = arr.shape
    min_dim = min(nrows, ncols)
    use_angular = infant_acuity_cpd is not None
    if use_angular and fov_deg is None:
        raise ValueError("fov_deg must be provided when infant_acuity_cpd is set")

    if sigmas is not None:
        sigma_arr = np.asarray(sigmas, dtype=np.float64)
        if sigma_arr.ndim != 1 or sigma_arr.size == 0:
            raise ValueError("sigmas must be a non-empty 1D sequence of positive numbers")
        if np.any(sigma_arr <= 0):
            raise ValueError("All sigma values must be positive")
    else:
        if n_steps is None:
            n_steps = max(1, int(np.floor(np.log2(max(min_dim, 2)))) - 1)
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        if sigma_max is None:
            sigma_max = max(float(sigma_min), min_dim / 4.0)
        sigma_arr = np.geomspace(float(sigma_min), float(sigma_max), num=n_steps)

    scale_weights: np.ndarray | None = None
    details: dict[str, Any] = {"sigmas": sigma_arr, "metric": metric}
    sigmas_deg: np.ndarray | None = None
    ppd_v = ppd_h = 1.0

    if use_angular and fov_deg is not None and infant_acuity_cpd is not None:
        fov_v, fov_h = fov_deg
        ppd_v = nrows / fov_v
        ppd_h = ncols / fov_h
        sigma_cutoff_deg = acuity_to_gaussian_sigma_deg(infant_acuity_cpd)
        if sigmas is None:
            sigma_min_deg = float(sigma_min) / max(ppd_v, ppd_h)
            sigma_max_deg = (
                (min_dim / 4.0) / min(ppd_v, ppd_h)
                if sigma_max is None
                else float(sigma_max) / min(ppd_v, ppd_h)
            )
            sigmas_deg = np.geomspace(
                sigma_min_deg,
                max(sigma_min_deg, sigma_max_deg),
                num=sigma_arr.size,
            )
        else:
            sigmas_deg = sigma_arr / float(np.sqrt(ppd_v * ppd_h))

        scale_weights = scale_inclusion_weights_ascending_sigma(sigmas_deg, sigma_cutoff_deg)
        details.update(
            {
                "sigmas_deg": sigmas_deg,
                "sigma_cutoff_deg": sigma_cutoff_deg,
                "infant_scale_weights": scale_weights,
                "infant_acuity_cpd": float(infant_acuity_cpd),
            }
        )

    base = arr
    if normalize_l2:
        norm = float(np.sqrt(np.einsum("ij,ij", base, base)))
        if norm <= 1e-15:
            zeros = np.zeros(sigma_arr.size, dtype=np.float64)
            return ChannelMSSCResult(
                complexity=0.0,
                partial_complexities=zeros,
                details=details,
            )
        base = base / norm

    profile = np.empty(sigma_arr.size, dtype=np.float64)
    prev = base
    if sigmas_deg is not None:
        for k, s_deg in enumerate(sigmas_deg):
            curr = gaussian_filter(
                base,
                sigma=(float(s_deg * ppd_v), float(s_deg * ppd_h)),
                mode=border_mode,
            )
            profile[k] = _pair_partial_complexity(prev, curr, metric=metric)
            prev = curr
    else:
        for k, sigma in enumerate(sigma_arr):
            curr = gaussian_filter(base, sigma=float(sigma), mode=border_mode)
            profile[k] = _pair_partial_complexity(prev, curr, metric=metric)
            prev = curr

    return ChannelMSSCResult(
        complexity=_sum_profile(profile, skip_first, scale_weights),
        partial_complexities=profile,
        details=details,
    )


def mssc_fourier_transform(
    channel: np.ndarray,
    *,
    n_steps: int | None = None,
    depth: int | None = None,
    skip_first: bool = False,
    metric: Literal["overlap", "detail_energy"] = "overlap",
    normalize_l2: bool = True,
    smooth_mask: bool = True,
    infant_acuity_cpd: float | None = None,
    fov_deg: tuple[float, float] | None = None,
) -> ChannelMSSCResult:
    """4. MSSC via Fourier-transform low-pass coarse-graining.

    Follows the frequency-domain circular low-pass mask coarse-graining from
    the reference ``complexity_colour_fft`` / ``mssc.core`` implementation.
    When ``infant_acuity_cpd`` and ``fov_deg`` are provided, frequency cutoffs
    are defined in cycles per degree (handling anisotropic portrait/landscape
    fields of view) and scales above ``infant_acuity_cpd`` are excluded from
    the summed complexity.
    """
    arr = np.asarray(channel, dtype=np.float64)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D channel array, got shape {arr.shape}")

    if n_steps is not None and depth is not None:
        raise ValueError("Specify at most one of n_steps or depth")
    if n_steps is not None:
        if n_steps <= 0:
            raise ValueError("n_steps must be positive")
        total_depth = n_steps + 1
    elif depth is not None:
        if depth < 2:
            raise ValueError("depth must be at least 2")
        total_depth = depth
    else:
        total_depth = 15

    num_partials = total_depth - 1
    use_angular = infant_acuity_cpd is not None
    if use_angular and fov_deg is None:
        raise ValueError("fov_deg must be provided when infant_acuity_cpd is set")

    base = arr
    if normalize_l2:
        norm = float(np.sqrt(np.einsum("ij,ij", base, base)))
        if norm <= 1e-15:
            zeros = np.zeros(num_partials, dtype=np.float64)
            return ChannelMSSCResult(
                complexity=0.0,
                partial_complexities=zeros,
                details={"depth": total_depth, "metric": metric},
            )
        base = base / norm

    nrows, ncols = base.shape
    cy = nrows // 2
    cx = ncols // 2
    yy, xx = np.ogrid[:nrows, :ncols]
    dft_shift = np.fft.fftshift(np.fft.fft2(base))

    profile = np.empty(num_partials, dtype=np.float64)
    prev = base

    if use_angular and fov_deg is not None and infant_acuity_cpd is not None:
        fov_v, fov_h = fov_deg
        freq_cpd = np.hypot((yy - cy) / fov_v, (xx - cx) / fov_h)
        nyquist_cpd = min(nrows / (2.0 * fov_v), ncols / (2.0 * fov_h))
        min_cpd = max(1.0 / fov_v, 1.0 / fov_h)
        if nyquist_cpd <= min_cpd:
            nyquist_cpd = min_cpd * 2.0
        cpd_range = np.geomspace(nyquist_cpd, min_cpd, num=total_depth)
        scale_cpds = np.empty(num_partials, dtype=np.float64)

        for idx, iloop in enumerate(range(1, total_depth)):
            cutoff_cpd = float(cpd_range[iloop])
            scale_cpds[idx] = cutoff_cpd
            mask = (freq_cpd <= cutoff_cpd).astype(np.float64)

            if smooth_mask:
                ry = max(1.0, cutoff_cpd * fov_v)
                rx = max(1.0, cutoff_cpd * fov_h)
                if ry > 1.0 or rx > 1.0:
                    sy = max(0.5, 0.3 * ((ry * 2.0 - 2.0) * 0.5 - 1.0) + 0.8)
                    sx = max(0.5, 0.3 * ((rx * 2.0 - 2.0) * 0.5 - 1.0) + 0.8)
                    mask = gaussian_filter(mask, sigma=(sy, sx), mode="nearest")
                    dc_gain = float(mask[cy, cx])
                    if dc_gain > 0.0:
                        mask = mask / dc_gain

            dft_masked = dft_shift * mask
            curr = np.abs(np.fft.ifft2(np.fft.ifftshift(dft_masked))).astype(np.float64)
            profile[idx] = _pair_partial_complexity(prev, curr, metric=metric)
            prev = curr

        scale_weights = scale_inclusion_weights_descending(
            scale_cpds,
            infant_acuity_cpd,
            nyquist_cpd=nyquist_cpd,
        )
        return ChannelMSSCResult(
            complexity=_sum_profile(profile, skip_first, scale_weights),
            partial_complexities=profile,
            details={
                "depth": total_depth,
                "scale_cpds": scale_cpds,
                "infant_scale_weights": scale_weights,
                "infant_acuity_cpd": float(infant_acuity_cpd),
                "metric": metric,
            },
        )

    dist = np.hypot(yy - cy, xx - cx)
    max_radius = max(1.0, min(nrows, ncols) / 2.0)
    blur_range = np.geomspace(max_radius, 1.0, num=total_depth)
    radii = np.empty(num_partials, dtype=np.int64)

    for idx, iloop in enumerate(range(1, total_depth)):
        radius = max(1, int(blur_range[iloop]))
        radii[idx] = radius
        mask = (dist <= radius).astype(np.float64)

        if smooth_mask and radius > 1:
            # Matches OpenCV's GaussianBlur(mask, (2*radius - 1, 2*radius - 1), 0)
            ksize = radius * 2 - 1
            sigma = 0.3 * ((ksize - 1) * 0.5 - 1.0) + 0.8
            mask = gaussian_filter(mask, sigma=max(sigma, 0.5), mode="nearest")
            dc_gain = float(mask[cy, cx])
            if dc_gain > 0.0:
                mask = mask / dc_gain

        dft_masked = dft_shift * mask
        curr = np.abs(np.fft.ifft2(np.fft.ifftshift(dft_masked))).astype(np.float64)
        profile[idx] = _pair_partial_complexity(prev, curr, metric=metric)
        prev = curr

    return ChannelMSSCResult(
        complexity=_sum_profile(profile, skip_first),
        partial_complexities=profile,
        details={"depth": total_depth, "radii": radii, "metric": metric},
    )


def mssc_haar_detail(
    channel: np.ndarray,
    *,
    n_steps: int | None = None,
    skip_first: bool = False,
    eps: float = 1e-12,
    infant_acuity_cpd: float | None = None,
    fov_deg: tuple[float, float] | None = None,
) -> ChannelMSSCResult:
    """5. MSSC via Haar-like local detail channels ``(h_x, h_y, h_xy)``."""
    current = validate_square_channel(channel)
    original_size = current.shape[0]
    max_n = max_steps(original_size, block_size=2)
    if n_steps is None:
        n_steps = max_n
    if n_steps <= 0 or n_steps > max_n:
        raise ValueError(
            f"n_steps={n_steps} is out of range [1, {max_n}] for size {original_size}"
        )

    channel_energies = np.empty((n_steps, 3), dtype=np.float64)
    orientation_entropies = np.empty(n_steps, dtype=np.float64)

    for k in range(n_steps):
        h = haar_detail_vectors(current)
        channel_energies[k] = 0.5 * np.mean(h * h, axis=(0, 1))
        orientation_entropies[k] = orientation_entropy_from_h(h, eps=eps)
        current = block_coarse_grain(current, block_size=2)

    profile = np.sum(channel_energies, axis=1)
    scale_weights, infant_details = _block_scale_weights(
        original_size, 2, n_steps, infant_acuity_cpd, fov_deg
    )
    details: dict[str, Any] = {
        "haar_channel_energies": channel_energies,
        "orientation_entropy": orientation_entropies,
        "n_steps": n_steps,
    }
    details.update(infant_details)

    return ChannelMSSCResult(
        complexity=_sum_profile(profile, skip_first, scale_weights),
        partial_complexities=profile,
        details=details,
    )


def mssc_local_orientation_coherence(
    channel: np.ndarray,
    *,
    n_steps: int | None = None,
    skip_first: bool = False,
    connectivity: int = 4,
    coherence_metric: Literal["jstruct", "jnested", "jhetero", "organized"] = "jstruct",
    eps: float = 1e-15,
    infant_acuity_cpd: float | None = None,
    fov_deg: tuple[float, float] | None = None,
) -> ChannelMSSCResult:
    """6. MSSC via local orientation coherence ``q_k(x)`` over Haar-detail channels.

    Computes the full structural complexity decomposition from ``METRICS.md``:
    ``Jstruct``, ``Jnested``, ``Jhetero = Jstruct - Jnested``, along with
    scale-level ``Q_k``, ``D_k``, ``Cdetail_k``, and ``O_k = C_k * max(Q_k, 0)``.
    """
    if coherence_metric not in {"jstruct", "jnested", "jhetero", "organized"}:
        raise ValueError(
            "coherence_metric must be one of 'jstruct', 'jnested', 'jhetero', 'organized'"
        )

    current = validate_square_channel(channel)
    original_size = current.shape[0]
    max_n = max_steps(original_size, block_size=2)
    if n_steps is None:
        n_steps = max_n
    if n_steps <= 0 or n_steps > max_n:
        raise ValueError(
            f"n_steps={n_steps} is out of range [1, {max_n}] for size {original_size}"
        )

    lifted_energies = []
    lifted_q = []
    q_scale = np.empty(n_steps, dtype=np.float64)
    d_scale = np.empty(n_steps, dtype=np.float64)
    cdetail = np.empty(n_steps, dtype=np.float64)

    for k in range(n_steps):
        h = haar_detail_vectors(current)
        e_map = 0.5 * h * h
        q_map = local_orientation_coherence_map_from_h(h, connectivity=connectivity, eps=eps)

        factor = 2 ** (k + 1)
        lifted_energies.append(upscale_nearest(e_map, factor=factor))
        lifted_q.append(upscale_nearest(q_map, factor=factor))

        q_scale[k] = local_orientation_coherence_from_h(h, eps=max(eps, 1e-12))
        d_scale[k] = orientation_entropy_from_h(h, eps=max(eps, 1e-12))
        cdetail[k] = float(np.sum(0.5 * np.mean(h * h, axis=(0, 1))))

        current = block_coarse_grain(current, block_size=2)

    lifted_e_arr = np.asarray(lifted_energies, dtype=np.float64)
    lifted_q_arr = np.asarray(lifted_q, dtype=np.float64)
    weights = local_scale_orientation_weights(lifted_e_arr, lifted_q_arr)

    jstruct_profile = structural_complexity_profile_from_weights(weights, eps=eps)
    jnested_profile = nested_complexity_profile_from_weights(weights, eps=eps)
    jhetero_profile = heterogeneous_complexity_profile_from_weights(weights, eps=eps)
    organized_profile = cdetail * np.maximum(q_scale, 0.0)

    metric_map = {
        "jstruct": jstruct_profile,
        "jnested": jnested_profile,
        "jhetero": jhetero_profile,
        "organized": organized_profile,
    }
    selected_profile = metric_map[coherence_metric]

    scale_weights, infant_details = _block_scale_weights(
        original_size, 2, n_steps, infant_acuity_cpd, fov_deg
    )
    details: dict[str, Any] = {
        "coherence_metric": coherence_metric,
        "jstruct": float(jstruct_profile.sum()),
        "jstruct_profile": jstruct_profile,
        "jnested": float(jnested_profile.sum()),
        "jnested_profile": jnested_profile,
        "jhetero": float(jhetero_profile.sum()),
        "jhetero_profile": jhetero_profile,
        "cdetail": float(cdetail.sum()),
        "cdetail_profile": cdetail,
        "organized_profile": organized_profile,
        "coherence_profile": q_scale,
        "orientation_entropy_profile": d_scale,
        "n_steps": n_steps,
    }
    details.update(infant_details)

    return ChannelMSSCResult(
        complexity=_sum_profile(selected_profile, skip_first, scale_weights),
        partial_complexities=selected_profile,
        details=details,
    )
