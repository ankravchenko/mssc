"""Multi-Scale Structural Complexity (MSSC) package."""

from .api import MSSCResult, calculate_mssc
from .blocks import block_coarse_grain, max_steps, upscale_nearest
from .coarse_graining import (
    COARSE_GRAINING_METHODS,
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
    acuity_to_gaussian_sigma_deg,
    apply_infant_color_vision,
    infant_acuity_cpd,
    infant_color_gains,
    resolve_fov_degrees,
)
from .io import load_image, rgb_to_grayscale
from .orientation import (
    haar_channel_energy,
    haar_channel_energy_map,
    haar_channel_energy_profile,
    haar_detail_vectors,
    heterogeneous_complexity_profile_from_weights,
    lifted_haar_channel_energy_profile,
    lifted_local_orientation_coherence_profile,
    local_orientation_coherence,
    local_orientation_coherence_map,
    local_scale_orientation_weights,
    nested_complexity_profile_from_weights,
    orientation_entropy,
    structural_complexity_profile_from_weights,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "COARSE_GRAINING_METHODS",
    "ChannelMSSCResult",
    "MSSCResult",
    "TINY_EXPLORER_FOV_HORIZONTAL_DEG",
    "TINY_EXPLORER_FOV_VERTICAL_DEG",
    "acuity_to_gaussian_sigma_deg",
    "apply_infant_color_vision",
    "block_coarse_grain",
    "calculate_mssc",
    "infant_acuity_cpd",
    "infant_color_gains",
    "resolve_fov_degrees",
    "haar_channel_energy",
    "haar_channel_energy_map",
    "haar_channel_energy_profile",
    "haar_detail_vectors",
    "heterogeneous_complexity_profile_from_weights",
    "lifted_haar_channel_energy_profile",
    "lifted_local_orientation_coherence_profile",
    "load_image",
    "local_orientation_coherence",
    "local_orientation_coherence_map",
    "local_scale_orientation_weights",
    "max_steps",
    "mssc_block_averaging",
    "mssc_fourier_transform",
    "mssc_gaussian_blur",
    "mssc_haar_detail",
    "mssc_local_orientation_coherence",
    "mssc_nearest_neighbor_lifting",
    "nested_complexity_profile_from_weights",
    "orientation_entropy",
    "resolve_method_name",
    "rgb_to_grayscale",
    "structural_complexity_profile_from_weights",
    "upscale_nearest",
]
