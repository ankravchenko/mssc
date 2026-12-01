from __future__ import annotations

from typing import Literal

import numpy as np

# Default TinyExplorer (Cardiff Babylab) headcam field of view in degrees
# (portrait 9:16 orientation: 116 deg vertical x 80 deg horizontal).
TINY_EXPLORER_FOV_VERTICAL_DEG: float = 116.0
TINY_EXPLORER_FOV_HORIZONTAL_DEG: float = 80.0

AcuityModel = Literal["behavioral", "vep"]

# Normative grating acuity anchor points: (age_weeks, acuity_cpd)
# Behavioral: Mayer et al. (1995), IOVS (Teller Acuity Cards); Dobson & Teller (1978)
_BEHAVIORAL_ANCHORS_WEEKS = np.array(
    [0.0, 4.0, 8.7, 13.0, 26.0, 52.0, 104.0, 156.0, 208.0],
    dtype=np.float64,
)
_BEHAVIORAL_ANCHORS_CPD = np.array(
    [0.5, 1.0, 1.75, 3.0, 5.8, 10.0, 18.0, 25.0, 30.0],
    dtype=np.float64,
)

# Electrophysiological (Sweep VEP): Norcia & Tyler (1985), Vision Research
_VEP_ANCHORS_WEEKS = np.array(
    [0.0, 4.0, 8.7, 13.0, 26.0, 35.0, 52.0, 104.0],
    dtype=np.float64,
)
_VEP_ANCHORS_CPD = np.array(
    [4.0, 4.75, 8.0, 10.0, 14.0, 20.0, 25.0, 30.0],
    dtype=np.float64,
)

# Color vision cone-opponent maturation anchor points (age_weeks -> gain in [0, 1])
# Based on Teller (1998), Knoblauch et al. (2001), and Maule, Skelton & Franklin (2023):
# - Red-green (L-M) emerges ~6-8 weeks and matures over the first year.
# - Blue-yellow (S-(L+M)) lags red-green by ~4-6 weeks, emerging ~10-13 weeks.
_COLOR_ANCHORS_WEEKS = np.array(
    [0.0, 4.0, 8.0, 13.0, 20.0, 26.0, 39.0, 52.0],
    dtype=np.float64,
)
_RG_GAINS = np.array(
    [0.0, 0.15, 0.50, 0.75, 0.88, 0.93, 0.98, 1.0],
    dtype=np.float64,
)
_BY_GAINS = np.array(
    [0.0, 0.0, 0.15, 0.50, 0.75, 0.85, 0.95, 1.0],
    dtype=np.float64,
)

# Hunt-Pointer-Estevez D65-normalized linear sRGB -> LMS matrix
# (rows normalized to sum to 1 so neutral gray (v, v, v) maps to L=M=S=v)
_RAW_RGB_TO_LMS = np.array(
    [
        [0.31399022, 0.63951294, 0.04649755],
        [0.15537241, 0.75789446, 0.08670142],
        [0.01775239, 0.10944209, 0.87256922],
    ],
    dtype=np.float64,
)
_RGB_TO_LMS = _RAW_RGB_TO_LMS / _RAW_RGB_TO_LMS.sum(axis=1, keepdims=True)
_LMS_TO_RGB = np.linalg.inv(_RGB_TO_LMS)

# LMS -> Cone-Opponent (A = (L+M)/2, RG = L-M, BY = S - (L+M)/2)
_LMS_TO_OPP = np.array(
    [
        [0.5, 0.5, 0.0],
        [1.0, -1.0, 0.0],
        [-0.5, -0.5, 1.0],
    ],
    dtype=np.float64,
)
_OPP_TO_LMS = np.linalg.inv(_LMS_TO_OPP)
_RGB_TO_OPP = _LMS_TO_OPP @ _RGB_TO_LMS
_OPP_TO_RGB = _LMS_TO_RGB @ _OPP_TO_LMS

# Half-amplitude (-6 dB) Gaussian cutoff constant: sqrt(ln(2) / 2) / pi
_GAUSSIAN_HALF_AMP_CONST = float(np.sqrt(np.log(2.0) / 2.0) / np.pi)


def resolve_fov_degrees(
    image_shape: tuple[int, int],
    fov_vertical_deg: float | None = TINY_EXPLORER_FOV_VERTICAL_DEG,
    fov_horizontal_deg: float | None = TINY_EXPLORER_FOV_HORIZONTAL_DEG,
) -> tuple[float, float]:
    """Resolve ``(fov_vertical_deg, fov_horizontal_deg)`` for an image of shape ``(H, W)``.

    If one of the two FOV values is ``None``, it is inferred from the other
    using the image aspect ratio. If both are ``None``, falls back to the
    TinyExplorer defaults (116 deg vertical, 80 deg horizontal).
    """
    nrows, ncols = image_shape
    if nrows <= 0 or ncols <= 0:
        raise ValueError(f"Invalid image shape {image_shape}")

    if fov_vertical_deg is None and fov_horizontal_deg is None:
        fov_v = TINY_EXPLORER_FOV_VERTICAL_DEG
        fov_h = TINY_EXPLORER_FOV_HORIZONTAL_DEG
    elif fov_vertical_deg is None:
        fov_h = float(fov_horizontal_deg)  # type: ignore[arg-type]
        fov_v = fov_h * (nrows / ncols)
    elif fov_horizontal_deg is None:
        fov_v = float(fov_vertical_deg)
        fov_h = fov_v * (ncols / nrows)
    else:
        fov_v = float(fov_vertical_deg)
        fov_h = float(fov_horizontal_deg)

    if fov_v <= 0.0 or fov_h <= 0.0:
        raise ValueError(
            f"FOV values must be positive, got vertical={fov_v}, horizontal={fov_h}"
        )
    return fov_v, fov_h


def infant_acuity_cpd(
    age_weeks: float,
    acuity_model: AcuityModel = "behavioral",
) -> float:
    """Return estimated infant grating acuity in cycles per degree (cpd).

    Uses log-linear interpolation over normative developmental milestones:

    - ``"behavioral"``: Teller Acuity Cards / preferential looking norms
      (Mayer et al., 1995; Dobson & Teller, 1978).
    - ``"vep"``: Sweep Visual Evoked Potential norms (Norcia & Tyler, 1985).
    """
    age = float(age_weeks)
    if age < 0.0:
        raise ValueError(f"infant_age_weeks must be non-negative, got {age_weeks}")

    if acuity_model == "behavioral":
        weeks = _BEHAVIORAL_ANCHORS_WEEKS
        cpds = _BEHAVIORAL_ANCHORS_CPD
    elif acuity_model == "vep":
        weeks = _VEP_ANCHORS_WEEKS
        cpds = _VEP_ANCHORS_CPD
    else:
        raise ValueError("acuity_model must be 'behavioral' or 'vep'")

    log_cpd = float(np.interp(age, weeks, np.log(cpds)))
    return float(np.exp(log_cpd))


def infant_color_gains(age_weeks: float) -> tuple[float, float]:
    """Return ``(rg_gain, by_gain)`` in ``[0, 1]`` for red-green and blue-yellow channels.

    Models staggered cone-opponent maturation (Teller, 1998; Knoblauch et al.,
    2001; Maule, Skelton & Franklin, 2023): L-M (red-green) matures earlier
    than S-(L+M) (blue-yellow), while luminance is active from birth.
    """
    age = float(age_weeks)
    if age < 0.0:
        raise ValueError(f"infant_age_weeks must be non-negative, got {age_weeks}")

    rg = float(np.interp(age, _COLOR_ANCHORS_WEEKS, _RG_GAINS))
    by = float(np.interp(age, _COLOR_ANCHORS_WEEKS, _BY_GAINS))
    return rg, by


def apply_infant_color_vision(
    image: np.ndarray,
    age_weeks: float,
) -> tuple[np.ndarray, dict[str, float]]:
    """Simulate infant chromatic maturation on an ``(H, W, 3)`` RGB image.

    Transforms RGB to a D65-normalized cone-opponent space ``(A, RG, BY)``,
    attenuates the red-green (``L-M``) and blue-yellow (``S-(L+M)``) channels
    according to *age_weeks*, and transforms back to RGB.

    At ``age_weeks=0``, both chromatic gains are 0 and the output is achromatic
    (all three channels equal luminance ``A``). At ``age_weeks >= 52``, both
    gains are 1 and the image is unchanged.
    """
    rg_gain, by_gain = infant_color_gains(age_weeks)
    info = {"rg_gain": rg_gain, "by_gain": by_gain}

    arr = np.asarray(image, dtype=np.float64)
    if arr.ndim != 3 or arr.shape[-1] != 3:
        return arr, info

    if rg_gain >= 1.0 - 1e-12 and by_gain >= 1.0 - 1e-12:
        return arr, info

    in_min = float(arr.min())
    in_max = float(arr.max())

    opp = np.tensordot(arr, _RGB_TO_OPP.T, axes=([-1], [0]))
    opp[..., 1] *= rg_gain
    opp[..., 2] *= by_gain
    out = np.tensordot(opp, _OPP_TO_RGB.T, axes=([-1], [0]))

    # Keep within original dynamic range (e.g. [0, 1] or [-1, 1])
    low = 0.0 if in_min >= 0.0 else min(-1.0, in_min)
    high = 1.0 if in_max <= 1.0 else in_max
    out = np.clip(out, low, high)
    return out, info


def acuity_to_gaussian_sigma_deg(acuity_cpd: float) -> float:
    """Convert grating acuity (cpd) to half-amplitude Gaussian blur ``sigma`` in degrees."""
    if acuity_cpd <= 0.0:
        raise ValueError("acuity_cpd must be positive")
    return _GAUSSIAN_HALF_AMP_CONST / float(acuity_cpd)


def scale_inclusion_weights_descending(
    scale_cpds: np.ndarray,
    acuity_cpd: float,
    nyquist_cpd: float | None = None,
) -> np.ndarray:
    """Compute per-scale inclusion weights in ``[0, 1]`` for descending frequency scales.

    ``scale_cpds`` is a 1D array of cutoff frequencies (in cpd) ordered from
    highest frequency (finest scale) to lowest frequency (coarsest scale).
    Step ``i`` represents detail between ``f_hi`` (previous scale, or
    ``nyquist_cpd`` for ``i == 0``) and ``f_lo = scale_cpds[i]``. Frequencies
    above ``acuity_cpd`` receive weight 0; frequencies at or below
    ``acuity_cpd`` receive weight 1, with smooth log-linear fractional
    weighting on the boundary interval straddling ``acuity_cpd``.
    """
    freqs = np.asarray(scale_cpds, dtype=np.float64)
    n = freqs.size
    weights = np.zeros(n, dtype=np.float64)
    if n == 0:
        return weights

    for i in range(n):
        f_lo = freqs[i]
        if i > 0:
            f_hi = freqs[i - 1]
        elif nyquist_cpd is not None and nyquist_cpd > f_lo:
            f_hi = float(nyquist_cpd)
        else:
            f_hi = f_lo * 2.0

        if f_hi <= acuity_cpd:
            weights[i] = 1.0
        elif f_lo >= acuity_cpd:
            weights[i] = 0.0
        else:
            log_hi = np.log(max(f_hi, 1e-12))
            log_lo = np.log(max(f_lo, 1e-12))
            log_cut = np.log(max(acuity_cpd, 1e-12))
            denom = log_hi - log_lo
            weights[i] = float(np.clip((log_cut - log_lo) / denom, 0.0, 1.0)) if denom > 0 else 1.0

    return weights


def scale_inclusion_weights_ascending_sigma(
    sigmas_deg: np.ndarray,
    sigma_cutoff_deg: float,
) -> np.ndarray:
    """Compute per-scale inclusion weights in ``[0, 1]`` for ascending Gaussian ``sigmas_deg``.

    Step ``i`` represents detail between ``sigma_prev`` and ``sigma_curr``
    (with ``sigma_prev < sigma_curr``). Scales finer than ``sigma_cutoff_deg``
    (i.e. ``sigma_curr <= sigma_cutoff_deg``) are above infant acuity and get
    weight 0; scales coarser than ``sigma_cutoff_deg`` get weight 1; the
    straddling step gets its log-scale fraction above ``sigma_cutoff_deg``.
    """
    sigmas = np.asarray(sigmas_deg, dtype=np.float64)
    n = sigmas.size
    weights = np.zeros(n, dtype=np.float64)
    if n == 0:
        return weights

    for i in range(n):
        s_hi = sigmas[i]
        s_lo = sigmas[i - 1] if i > 0 else (s_hi * 0.5)
        if s_lo >= sigma_cutoff_deg:
            weights[i] = 1.0
        elif s_hi <= sigma_cutoff_deg:
            weights[i] = 0.0
        else:
            log_hi = np.log(max(s_hi, 1e-12))
            log_lo = np.log(max(s_lo, 1e-12))
            log_cut = np.log(max(sigma_cutoff_deg, 1e-12))
            denom = log_hi - log_lo
            weights[i] = float(np.clip((log_hi - log_cut) / denom, 0.0, 1.0)) if denom > 0 else 1.0

    return weights
