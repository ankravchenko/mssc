from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal

import numpy as np

from .coarse_graining import (
    COARSE_GRAINING_METHODS,
    POWER_OF_TWO_METHODS,
    ChannelMSSCResult,
    mssc_block_averaging,
    mssc_fourier_transform,
    mssc_gaussian_blur,
    mssc_haar_detail,
    mssc_local_orientation_coherence,
    mssc_nearest_neighbor_lifting,
    resolve_method_name,
)
from .infant_vision import (
    TINY_EXPLORER_FOV_HORIZONTAL_DEG,
    TINY_EXPLORER_FOV_VERTICAL_DEG,
    AcuityModel,
    apply_infant_color_vision,
    infant_acuity_cpd,
    resolve_fov_degrees,
)
from .io import ImageInput, load_image

_METHOD_DISPATCH: dict[str, Callable[..., ChannelMSSCResult]] = {
    "block_averaging": mssc_block_averaging,
    "nearest_neighbor_lifting": mssc_nearest_neighbor_lifting,
    "gaussian_blur": mssc_gaussian_blur,
    "fourier_transform": mssc_fourier_transform,
    "haar_detail": mssc_haar_detail,
    "local_orientation_coherence": mssc_local_orientation_coherence,
}


@dataclass
class MSSCResult:
    """Result returned by :func:`calculate_mssc`.

    Attributes
    ----------
    complexity:
        Total multi-scale structural complexity (averaged across channels for
        color images).
    partial_complexities:
        1D NumPy array of scale-resolved partial complexities (averaged across
        channels for color images).
    method:
        Canonical coarse-graining method name used.
    is_color:
        True if the input was processed as a multi-channel color image; False
        for grayscale / black-and-white images.
    num_channels:
        Number of channels processed (1 for grayscale, 3 for RGB).
    channel_complexities:
        Per-channel total complexity values.
    channel_partial_complexities:
        Per-channel partial complexity profiles.
    details:
        Method-specific diagnostics (e.g., ``sigmas``, ``radii``,
        ``haar_channel_energies``, ``jstruct``, ``jnested``, ``jhetero``).
        For multi-channel images, numeric diagnostics are averaged across
        channels and per-channel dictionaries are available under
        ``details["per_channel"]``.
    """

    complexity: float
    partial_complexities: np.ndarray
    method: str
    is_color: bool
    num_channels: int
    channel_complexities: tuple[float, ...]
    channel_partial_complexities: tuple[np.ndarray, ...]
    details: dict[str, Any] = field(default_factory=dict)


def _aggregate_details(channel_results: list[ChannelMSSCResult]) -> dict[str, Any]:
    if len(channel_results) == 1:
        return dict(channel_results[0].details)

    aggregated: dict[str, Any] = {}
    first_details = channel_results[0].details
    for key, value in first_details.items():
        all_values = [res.details[key] for res in channel_results if key in res.details]
        if len(all_values) != len(channel_results):
            continue
        if isinstance(value, np.ndarray) and np.issubdtype(value.dtype, np.number):
            if all(isinstance(v, np.ndarray) and v.shape == value.shape for v in all_values):
                aggregated[key] = np.mean(all_values, axis=0)
            else:
                aggregated[key] = value
        elif isinstance(value, (float, np.floating)):
            aggregated[key] = float(np.mean(all_values))
        else:
            aggregated[key] = value

    aggregated["per_channel"] = [dict(res.details) for res in channel_results]
    return aggregated


def calculate_mssc(
    image: ImageInput,
    method: str = "block_averaging",
    *,
    mode: Literal["auto", "grayscale", "rgb"] = "auto",
    size: int | Literal["auto"] | None = "auto",
    value_range: Literal["0_1", "minus1_1"] | None = None,
    skip_first: bool = False,
    infant_vision: bool = False,
    infant_age_weeks: float | None = None,
    fov_vertical_deg: float | None = TINY_EXPLORER_FOV_VERTICAL_DEG,
    fov_horizontal_deg: float | None = TINY_EXPLORER_FOV_HORIZONTAL_DEG,
    acuity_model: AcuityModel = "behavioral",
    **method_kwargs: Any,
) -> MSSCResult:
    """Calculate Multi-Scale Structural Complexity (MSSC) for a grayscale or color image.

    For color images, MSSC is computed independently for each channel and then
    averaged across channels.

    Parameters
    ----------
    image:
        Path to an image file, a ``PIL.Image.Image``, or a NumPy array
        (2D ``(H, W)`` for grayscale/black-and-white or 3D ``(H, W, C)`` for
        color).
    method:
        Coarse-graining implementation to use. Supported methods (and aliases):

        1. ``"block_averaging"`` (``"block_avg"``, ``"2x2"``):
           2x2 non-overlapping block averaging.
        2. ``"nearest_neighbor_lifting"`` (``"nn_lifting"``, ``"lifting"``):
           2x2 block coarse-graining with nearest-neighbor lifting back to the
           finer grid.
        3. ``"gaussian_blur"`` (``"gaussian"``, ``"blur"``):
           Multi-scale Gaussian blur coarse-graining.
        4. ``"fourier_transform"`` (``"fourier"``, ``"fft"``):
           Fourier-transform circular low-pass mask coarse-graining.
        5. ``"haar_detail"`` (``"haar"``, ``"haar_channels"``):
           Haar-like local detail channels ``(h_x, h_y, h_xy)``.
        6. ``"local_orientation_coherence"`` (``"orientation_coherence"``,
           ``"coherence"``, ``"jstruct"``, ``"jnested"``):
           Local orientation coherence ``q_k(x)`` weighted structural
           complexity (``Jstruct``, ``Jnested``, ``Jhetero``).
    mode:
        ``"auto"`` (default) preserves grayscale vs. color from *image*;
        ``"grayscale"`` converts to 2D grayscale; ``"rgb"`` converts to 3-channel RGB.
    size:
        ``"auto"`` (default) resizes to the nearest power-of-two square only when
        required by the chosen method; an ``int`` forces ``(size, size)``;
        ``None`` disables resizing.
    value_range:
        Optional intensity range: ``None`` (default: files/uint8 scaled to
        ``[0, 1]``, float arrays unchanged), ``"0_1"``, or ``"minus1_1"``.
    skip_first:
        If True, omit the finest scale ``k = 0`` from the summed total
        ``complexity`` (it remains present in ``partial_complexities``).
    infant_vision:
        If True, apply the infant developmental trajectory: attenuate chromatic
        cone-opponent channels (red-green ``L-M`` and blue-yellow ``S-(L+M)``)
        and exclude spatial frequencies above the infant's grating acuity from
        the summed total complexity.
    infant_age_weeks:
        Infant age in weeks (required when ``infant_vision=True``).
    fov_vertical_deg:
        Vertical field of view of the image/camera in degrees. Defaults to
        ``116.0`` (TinyExplorer portrait 9:16 headcam). If ``None``, inferred
        from ``fov_horizontal_deg`` and the image aspect ratio.
    fov_horizontal_deg:
        Horizontal field of view of the image/camera in degrees. Defaults to
        ``80.0`` (TinyExplorer portrait 9:16 headcam). If ``None``, inferred
        from ``fov_vertical_deg`` and the image aspect ratio.
    acuity_model:
        Normative infant grating acuity curve: ``"behavioral"`` (default,
        Mayer et al. 1995 / Teller Acuity Cards) or ``"vep"`` (Norcia & Tyler
        1985 / Sweep VEP).
    **method_kwargs:
        Additional keyword arguments forwarded to the selected coarse-graining
        function (for example ``n_steps``, ``block_size``, ``sigmas``,
        ``depth``, ``metric``, ``normalize_l2``, ``connectivity``,
        ``coherence_metric``).

    Returns
    -------
    MSSCResult
        Structured result containing ``complexity``, ``partial_complexities``,
        per-channel values, and method-specific diagnostics.
    """
    raw_key = method.strip().lower().replace("-", "_").replace(" ", "_")
    canonical_method = resolve_method_name(method)

    kwargs = dict(method_kwargs)
    if (
        canonical_method == "local_orientation_coherence"
        and "coherence_metric" not in kwargs
        and raw_key in {"jstruct", "jnested"}
    ):
        kwargs["coherence_metric"] = raw_key

    require_pow2 = canonical_method in POWER_OF_TWO_METHODS
    arr = load_image(
        image,
        mode=mode,
        size=size,
        value_range=value_range,
        require_power_of_two=require_pow2,
    )

    infant_summary: dict[str, Any] | None = None
    if infant_vision:
        if infant_age_weeks is None:
            raise ValueError("infant_age_weeks must be provided when infant_vision=True")
        acuity = infant_acuity_cpd(infant_age_weeks, acuity_model=acuity_model)
        fov_v, fov_h = resolve_fov_degrees(
            (arr.shape[0], arr.shape[1]),
            fov_vertical_deg=fov_vertical_deg,
            fov_horizontal_deg=fov_horizontal_deg,
        )
        arr, color_info = apply_infant_color_vision(arr, infant_age_weeks)
        kwargs["infant_acuity_cpd"] = acuity
        kwargs["fov_deg"] = (fov_v, fov_h)
        infant_summary = {
            "age_weeks": float(infant_age_weeks),
            "acuity_model": acuity_model,
            "acuity_cpd": acuity,
            "fov_vertical_deg": fov_v,
            "fov_horizontal_deg": fov_h,
            "rg_gain": color_info["rg_gain"],
            "by_gain": color_info["by_gain"],
        }

    runner = _METHOD_DISPATCH[canonical_method]

    if arr.ndim == 2:
        res = runner(arr, skip_first=skip_first, **kwargs)
        details = dict(res.details)
        if infant_summary is not None:
            details["infant_vision"] = infant_summary
        return MSSCResult(
            complexity=float(res.complexity),
            partial_complexities=res.partial_complexities,
            method=canonical_method,
            is_color=False,
            num_channels=1,
            channel_complexities=(float(res.complexity),),
            channel_partial_complexities=(res.partial_complexities,),
            details=details,
        )

    num_channels = arr.shape[-1]
    channel_results = [
        runner(arr[..., c], skip_first=skip_first, **kwargs)
        for c in range(num_channels)
    ]

    mean_complexity = float(np.mean([r.complexity for r in channel_results]))
    mean_partials = np.mean(
        [r.partial_complexities for r in channel_results],
        axis=0,
    )
    details = _aggregate_details(channel_results)
    if infant_summary is not None:
        details["infant_vision"] = infant_summary

    return MSSCResult(
        complexity=mean_complexity,
        partial_complexities=mean_partials,
        method=canonical_method,
        is_color=True,
        num_channels=num_channels,
        channel_complexities=tuple(float(r.complexity) for r in channel_results),
        channel_partial_complexities=tuple(r.partial_complexities for r in channel_results),
        details=details,
    )


__all__ = [
    "COARSE_GRAINING_METHODS",
    "MSSCResult",
    "calculate_mssc",
]
