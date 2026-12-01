from __future__ import annotations

import numpy as np

from .blocks import block_coarse_grain, max_steps, upscale_nearest, validate_square_channel


def _neighbor_shifts(connectivity: int) -> list[tuple[int, int]]:
    if connectivity == 4:
        return [(0, 1), (1, 0)]
    if connectivity == 8:
        return [(0, 1), (1, 0), (1, 1), (1, -1)]
    raise ValueError("connectivity must be 4 or 8")


def haar_detail_vectors(channel: np.ndarray) -> np.ndarray:
    """Compute local Haar-like detail vectors ``(h_x, h_y, h_xy)`` on 2x2 blocks.

    For each non-overlapping 2x2 block ``[[a, b], [c, d]]``::

        h_x  = (a + c - b - d) / 4
        h_y  = (a + b - c - d) / 4
        h_xy = (a - b - c + d) / 4

    Returns an array of shape ``(L/2, L/2, 3)``.
    """
    img = validate_square_channel(channel)
    size = img.shape[0]
    if size % 2 != 0:
        raise ValueError(f"Channel size {size} must be divisible by 2")

    a = img[0::2, 0::2]
    b = img[0::2, 1::2]
    c = img[1::2, 0::2]
    d = img[1::2, 1::2]

    h_x = (a + c - b - d) / 4.0
    h_y = (a + b - c - d) / 4.0
    h_xy = (a - b - c + d) / 4.0

    return np.stack([h_x, h_y, h_xy], axis=-1)


def haar_channel_energy(channel: np.ndarray) -> np.ndarray:
    """Per-channel Haar detail energies ``E_alpha = 0.5 * mean(h_alpha^2)`` of shape ``(3,)``."""
    h = haar_detail_vectors(channel)
    return 0.5 * np.mean(h * h, axis=(0, 1))


def haar_channel_energy_map(channel: np.ndarray) -> np.ndarray:
    """Local Haar-channel energies ``E_{B,alpha} = 0.5 * h_{B,alpha}^2`` of shape ``(L/2, L/2, 3)``."""
    h = haar_detail_vectors(channel)
    return 0.5 * h * h


def haar_channel_energy_profile(
    channel: np.ndarray,
    n_steps: int | None = None,
) -> np.ndarray:
    """Per-scale Haar detail channel energies ``E_{k,alpha}`` of shape ``(n_steps, 3)``."""
    current = validate_square_channel(channel)
    max_n = max_steps(current.shape[0], block_size=2)
    if n_steps is None:
        n_steps = max_n
    if n_steps > max_n:
        raise ValueError(f"n_steps={n_steps} exceeds maximum {max_n} for size {current.shape[0]}")

    profile = []
    for _ in range(n_steps):
        profile.append(haar_channel_energy(current))
        current = block_coarse_grain(current, block_size=2)
    return np.asarray(profile, dtype=np.float64)


def lifted_haar_channel_energy_profile(
    channel: np.ndarray,
    n_steps: int | None = None,
) -> np.ndarray:
    """Per-scale Haar-channel energies lifted to the original grid, shape ``(n_steps, L, L, 3)``."""
    current = validate_square_channel(channel)
    original_size = current.shape[0]
    max_n = max_steps(original_size, block_size=2)
    if n_steps is None:
        n_steps = max_n
    if n_steps > max_n:
        raise ValueError(f"n_steps={n_steps} exceeds maximum {max_n} for size {original_size}")

    lifted_profile = []
    for k in range(n_steps):
        energy_map = haar_channel_energy_map(current)
        factor = 2 ** (k + 1)
        lifted = upscale_nearest(energy_map, factor=factor)
        lifted_profile.append(lifted)
        current = block_coarse_grain(current, block_size=2)
    return np.asarray(lifted_profile, dtype=np.float64)


def local_orientation_coherence_from_h(
    h: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Scale-level energy-weighted nematic coherence ``Q_k`` of Haar-detail directions."""
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 3:
        raise ValueError("h must have shape (n, n, d)")

    energy = np.sum(h * h, axis=-1)
    total_energy = float(np.sum(energy))
    if total_energy <= eps:
        return 0.0

    d = h.shape[-1]
    unit = h / np.sqrt(energy + eps)[..., None]

    values = []
    weights = []

    if h.shape[1] > 1:
        dot_x = np.sum(unit[:, :-1, :] * unit[:, 1:, :], axis=-1)
        w_x = np.sqrt(energy[:, :-1] * energy[:, 1:])
        values.append(dot_x * dot_x)
        weights.append(w_x)

    if h.shape[0] > 1:
        dot_y = np.sum(unit[:-1, :, :] * unit[1:, :, :], axis=-1)
        w_y = np.sqrt(energy[:-1, :] * energy[1:, :])
        values.append(dot_y * dot_y)
        weights.append(w_y)

    if not values:
        return 0.0

    value = np.concatenate([v.ravel() for v in values])
    weight = np.concatenate([w.ravel() for w in weights])
    weight_sum = float(np.sum(weight))
    if weight_sum <= eps:
        return 0.0

    mean_dot2 = float(np.sum(weight * value) / weight_sum)
    baseline = 1.0 / d
    coherence = (mean_dot2 - baseline) / (1.0 - baseline)
    return float(max(coherence, 0.0))


def local_orientation_coherence(
    channel: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Compute scale-level orientation coherence ``Q_k`` for one RG layer."""
    return local_orientation_coherence_from_h(haar_detail_vectors(channel), eps=eps)


def local_orientation_coherence_map_from_h(
    h: np.ndarray,
    connectivity: int = 4,
    eps: float = 1e-15,
) -> np.ndarray:
    """Block-level nematic orientation coherence map ``q_k(B)`` of shape ``(n, n)``."""
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 3:
        raise ValueError("h must have shape (n, n, d)")

    nrows, ncols, d = h.shape
    qsum = np.zeros((nrows, ncols), dtype=np.float64)
    wsum = np.zeros((nrows, ncols), dtype=np.float64)

    if nrows == 0 or ncols == 0 or (nrows == 1 and ncols == 1):
        return np.zeros((nrows, ncols), dtype=np.float64)

    energy = np.sum(h * h, axis=-1)
    unit = np.zeros_like(h, dtype=np.float64)
    valid = energy > eps
    unit[valid] = h[valid] / np.sqrt(energy[valid])[:, None]

    for dr, dc in _neighbor_shifts(connectivity):
        if dr >= 0:
            src_r = slice(0, nrows - dr)
            dst_r = slice(dr, nrows)
        else:
            src_r = slice(-dr, nrows)
            dst_r = slice(0, nrows + dr)

        if dc >= 0:
            src_c = slice(0, ncols - dc)
            dst_c = slice(dc, ncols)
        else:
            src_c = slice(-dc, ncols)
            dst_c = slice(0, ncols + dc)

        if (src_r.stop - src_r.start) <= 0 or (src_c.stop - src_c.start) <= 0:
            continue

        unit_a = unit[src_r, src_c]
        unit_b = unit[dst_r, dst_c]
        energy_a = energy[src_r, src_c]
        energy_b = energy[dst_r, dst_c]

        weight = np.sqrt(energy_a * energy_b)
        dot = np.sum(unit_a * unit_b, axis=-1)
        value = dot * dot

        qsum[src_r, src_c] += weight * value
        qsum[dst_r, dst_c] += weight * value
        wsum[src_r, src_c] += weight
        wsum[dst_r, dst_c] += weight

    qmap = np.zeros((nrows, ncols), dtype=np.float64)
    valid_blocks = wsum > eps
    if not np.any(valid_blocks):
        return qmap

    mean_dot2 = np.zeros_like(qmap)
    mean_dot2[valid_blocks] = qsum[valid_blocks] / wsum[valid_blocks]

    baseline = 1.0 / d
    qmap[valid_blocks] = (mean_dot2[valid_blocks] - baseline) / (1.0 - baseline)
    return np.maximum(qmap, 0.0)


def local_orientation_coherence_map(
    channel: np.ndarray,
    connectivity: int = 4,
    eps: float = 1e-15,
) -> np.ndarray:
    """Return block-level local orientation coherence map of shape ``(L/2, L/2)``."""
    return local_orientation_coherence_map_from_h(
        haar_detail_vectors(channel),
        connectivity=connectivity,
        eps=eps,
    )


def orientation_entropy_from_h(
    h: np.ndarray,
    eps: float = 1e-12,
) -> float:
    """Normalized entropy ``D_k`` of the energy-weighted Haar orientation tensor."""
    h = np.asarray(h, dtype=np.float64)
    if h.ndim != 3:
        raise ValueError("h must have shape (n, n, d)")

    d = h.shape[-1]
    flat = h.reshape(-1, d)
    energy = np.sum(flat * flat, axis=-1)
    total_energy = float(np.sum(energy))
    if total_energy <= eps:
        return 0.0

    m_tensor = (flat.T @ flat) / total_energy
    eigvals = np.clip(np.linalg.eigvalsh(m_tensor), 0.0, None)
    norm = float(np.sum(eigvals))
    if norm <= eps:
        return 0.0

    eigvals = eigvals / norm
    eigvals = eigvals[eigvals > eps]
    if len(eigvals) == 0 or d <= 1:
        return 0.0

    entropy = -float(np.sum(eigvals * np.log(eigvals))) / np.log(d)
    return float(entropy)


def orientation_entropy(channel: np.ndarray, eps: float = 1e-12) -> float:
    """Compute within-scale orientation diversity ``D_k`` for one RG layer."""
    return orientation_entropy_from_h(haar_detail_vectors(channel), eps=eps)


def lifted_local_orientation_coherence_profile(
    channel: np.ndarray,
    n_steps: int | None = None,
    connectivity: int = 4,
    eps: float = 1e-15,
) -> np.ndarray:
    """Return local coherence maps ``q_k(x)`` lifted to original grid, shape ``(n_steps, L, L)``."""
    current = validate_square_channel(channel)
    original_size = current.shape[0]
    max_n = max_steps(original_size, block_size=2)
    if n_steps is None:
        n_steps = max_n
    if n_steps > max_n:
        raise ValueError(f"n_steps={n_steps} exceeds maximum {max_n} for size {original_size}")

    lifted_profile = []
    for k in range(n_steps):
        qmap = local_orientation_coherence_map(
            current,
            connectivity=connectivity,
            eps=eps,
        )
        factor = 2 ** (k + 1)
        lifted_profile.append(upscale_nearest(qmap, factor=factor))
        current = block_coarse_grain(current, block_size=2)
    return np.asarray(lifted_profile, dtype=np.float64)


def local_scale_orientation_weights(
    lifted_channel_energy_profile: np.ndarray,
    lifted_local_q_profile: np.ndarray,
) -> np.ndarray:
    """Compute local organized weights ``W_{k,alpha}(x) = max(q_k(x), 0) * E_{k,alpha}(x)``."""
    e = np.asarray(lifted_channel_energy_profile, dtype=np.float64)
    q = np.asarray(lifted_local_q_profile, dtype=np.float64)
    if e.ndim != 4 or q.ndim != 3 or e.shape[:3] != q.shape:
        raise ValueError("Incompatible shapes for lifted channel energy and local coherence profiles")
    return e * np.maximum(q, 0.0)[..., None]


def structural_complexity_profile_from_weights(
    local_weight_profile: np.ndarray,
    eps: float = 1e-15,
) -> np.ndarray:
    """Compute ``Jstruct_k`` from local organized weights ``W_{k,alpha}(x)``."""
    w = np.asarray(local_weight_profile, dtype=np.float64)
    if w.ndim != 4:
        raise ValueError("local_weight_profile must have shape (n_steps, L, L, d)")

    n_steps = w.shape[0]
    total_weight = float(np.sum(w))
    if total_weight <= eps:
        return np.zeros(n_steps, dtype=np.float64)

    n_pix = w.shape[1] * w.shape[2]
    channel_mass = np.sum(w, axis=(1, 2))
    p = channel_mass / total_weight

    profile = np.zeros_like(channel_mass)
    mask = p > eps
    profile[mask] = -p[mask] * np.log(p[mask])
    return (total_weight / n_pix) * np.sum(profile, axis=1)


def nested_complexity_profile_from_weights(
    local_weight_profile: np.ndarray,
    eps: float = 1e-15,
) -> np.ndarray:
    """Compute ``Jnested_k`` from local organized weights ``W_{k,alpha}(x)``."""
    w = np.asarray(local_weight_profile, dtype=np.float64)
    if w.ndim != 4:
        raise ValueError("local_weight_profile must have shape (n_steps, L, L, d)")

    jnested = np.zeros(w.shape[0], dtype=np.float64)
    wtot = np.sum(w, axis=(0, 3))
    valid_points = wtot > eps
    if not np.any(valid_points):
        return jnested

    for k in range(w.shape[0]):
        ratio = np.ones_like(w[k])
        np.divide(w[k], wtot[..., None], out=ratio, where=valid_points[..., None])

        terms = np.zeros_like(w[k])
        mask = (w[k] > eps) & valid_points[..., None]
        terms[mask] = -w[k][mask] * np.log(ratio[mask])
        jnested[k] = float(np.mean(np.sum(terms, axis=-1)))
    return jnested


def heterogeneous_complexity_profile_from_weights(
    local_weight_profile: np.ndarray,
    eps: float = 1e-15,
) -> np.ndarray:
    """Compute ``Jhetero_k = Jstruct_k - Jnested_k`` from local organized weights."""
    struct_profile = structural_complexity_profile_from_weights(local_weight_profile, eps=eps)
    nested_profile = nested_complexity_profile_from_weights(local_weight_profile, eps=eps)
    hetero = struct_profile - nested_profile
    tiny_negative = hetero > -1e-12
    hetero = hetero.copy()
    hetero[tiny_negative] = np.maximum(hetero[tiny_negative], 0.0)
    return hetero
