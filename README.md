# mssc

Python package for computing **Multi-Scale Structural Complexity (MSSC)** on black-and-white (grayscale) and color images using six coarse-graining implementations.

For color images, MSSC is computed independently for each channel (R, G, B) and then averaged across channels.

## Installation

```bash
pip install -e .
```

With test dependencies:

```bash
pip install -e ".[dev]"
```

## Quick Start

```python
from mssc import calculate_mssc

# Grayscale or color image (file path, PIL.Image, or NumPy array)
result = calculate_mssc("test.jpg", method="block_averaging")
print("Total MSSC:", result.complexity)
print("Partial complexities:", result.partial_complexities)
print("Per-channel complexities:", result.channel_complexities)
```

## Coarse-Graining Methods

Pass `method` to `calculate_mssc(image, method=...)`:

| # | Method name | Aliases | Description |
|---|-------------|---------|-------------|
| 1 | `"block_averaging"` | `"block_avg"`, `"block"`, `"2x2"` | Iterative `2 x 2` non-overlapping block averaging ($C_k = \frac{1}{2}\,\text{mean}((f_k - U f_{k+1})^2)$). |
| 2 | `"nearest_neighbor_lifting"` | `"nn_lifting"`, `"lifting"`, `"nearest_neighbor"` | `2 x 2` block coarse-graining lifted back to the original finer grid at every scale. Supports `metric="detail_energy"` or `"overlap"`. |
| 3 | `"gaussian_blur"` | `"gaussian"`, `"blur"` | Multi-scale Gaussian blur coarse-graining with geometrically spaced `sigmas`. |
| 4 | `"fourier_transform"` | `"fourier"`, `"fft"` | 2D FFT circular low-pass mask coarse-graining with smoothed frequency cutoffs. |
| 5 | `"haar_detail"` | `"haar"`, `"haar_channels"` | Haar-like local detail channels $(h_x, h_y, h_{xy})$ on `2 x 2` blocks; also returns per-channel Haar energies and orientation entropy $D_k$. |
| 6 | `"local_orientation_coherence"` | `"orientation_coherence"`, `"coherence"`, `"jstruct"`, `"jnested"` | Local nematic orientation coherence $q_k(x)$ weighted structural complexity (`Jstruct`, `Jnested`, `Jhetero`, `Q_k`, `D_k`). Select the primary output via `coherence_metric` (`"jstruct"`, `"jnested"`, `"jhetero"`, or `"organized"`). |

## Examples

```python
import numpy as np
from mssc import calculate_mssc

# 1. 2x2 non-overlapping block averaging
res1 = calculate_mssc("test.jpg", method="block_averaging")

# 2. Nearest-neighbor lifting back to the finer grid
res2 = calculate_mssc("test.jpg", method="nearest_neighbor_lifting", metric="overlap", normalize_l2=True)

# 3. Gaussian blur
res3 = calculate_mssc("test.jpg", method="gaussian_blur", n_steps=8)

# 4. Fourier transform
res4 = calculate_mssc("test.jpg", method="fourier_transform", depth=15)

# 5. Haar-like local detail channels
res5 = calculate_mssc("test.jpg", method="haar_detail")
haar_energies = res5.details["haar_channel_energies"]

# 6. Local orientation coherence
res6 = calculate_mssc("test.jpg", method="local_orientation_coherence", coherence_metric="jnested")
print(res6.details["jstruct"], res6.details["jnested"], res6.details["jhetero"])

# Black-and-white / grayscale array or forced grayscale mode
gray = np.random.default_rng(0).random((128, 128))
res_bw = calculate_mssc(gray, method="fourier_transform")
res_forced_gray = calculate_mssc("test.jpg", method="block_averaging", mode="grayscale")
```

## Infant Vision Developmental Trajectory

Enable `infant_vision=True` with `infant_age_weeks` to model infant visual development:

1. **Spatial acuity cutoff**: Excludes spatial frequencies above the infant's grating acuity (in cycles per degree) from the summed total complexity, using either `"behavioral"` (Mayer et al. 1995 / Teller Acuity Cards) or `"vep"` (Norcia & Tyler 1985) norms.
2. **Color vision maturation**: Attenuates cone-opponent red-green ($L - M$) and blue-yellow ($S - (L + M)$) channels according to age (Teller 1998; Knoblauch et al. 2001; Maule et al. 2023), while keeping luminance active from birth.
3. **Field of view (FOV)**: Defaults to the TinyExplorer (Cardiff Babylab) portrait 9:16 headcam (`fov_vertical_deg=116.0`, `fov_horizontal_deg=80.0`). Pass custom FOV values (or set one to `None` to infer it from the image aspect ratio).

```python
from mssc import calculate_mssc

# Portrait 9:16 headcam frame (keep native aspect ratio with size=None)
res_4wk = calculate_mssc(
    "frame.jpg",
    method="fourier_transform",
    size=None,
    infant_vision=True,
    infant_age_weeks=4.0,
    fov_vertical_deg=116.0,
    fov_horizontal_deg=80.0,
    acuity_model="behavioral",
)
print(res_4wk.complexity, res_4wk.details["infant_vision"])
```

## Running Tests

```bash
pytest
```
