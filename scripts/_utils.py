"""Private validation and numerical helpers shared by the skill modules.

These helpers keep the public modules small and, more importantly, make the
handling of missing values, irregular ages, weights, and random state explicit.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def as_float_array(
    values,
    name: str,
    *,
    ndim: Optional[int] = None,
    allow_nan: bool = True,
    min_size: int = 1,
) -> np.ndarray:
    """Convert an input to a float array and validate its basic shape."""
    try:
        arr = np.asarray(values, dtype=float)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 必须是可转换为数值的数组。") from exc
    if ndim is not None and arr.ndim != ndim:
        raise ValueError(f"{name} 必须是 {ndim} 维数组，实际为 {arr.ndim} 维。")
    if arr.size < min_size:
        raise ValueError(f"{name} 至少需要 {min_size} 个元素。")
    if np.any(np.isinf(arr)):
        raise ValueError(f"{name} 含有无穷值。")
    if not allow_nan and not np.all(np.isfinite(arr)):
        raise ValueError(f"{name} 含有 NaN 或无穷值。")
    return arr


def validate_same_length(*named_arrays: Tuple[str, np.ndarray]) -> None:
    """Raise a useful error when one-dimensional inputs have different sizes."""
    lengths = {name: np.asarray(value).shape[0] for name, value in named_arrays}
    if len(set(lengths.values())) != 1:
        detail = ", ".join(f"{name}={length}" for name, length in lengths.items())
        raise ValueError(f"输入长度必须一致（{detail}）。")


def prepare_interpolation(
    ages,
    values,
    *,
    name: str = "series",
) -> Tuple[np.ndarray, np.ndarray]:
    """Sort an age/value series, remove invalid rows, and average duplicate ages."""
    x = as_float_array(ages, f"{name}.ages", ndim=1, allow_nan=False)
    y = as_float_array(values, f"{name}.values", ndim=1)
    validate_same_length((f"{name}.ages", x), (f"{name}.values", y))

    mask = np.isfinite(y)
    if not np.any(mask):
        raise ValueError(f"{name} 没有可用于插值的有限值。")
    x, y = x[mask], y[mask]
    order = np.argsort(x, kind="mergesort")
    x, y = x[order], y[order]

    unique_x, inverse = np.unique(x, return_inverse=True)
    if len(unique_x) != len(x):
        unique_y = np.full(len(unique_x), np.nan)
        for i in range(len(unique_x)):
            group = y[inverse == i]
            unique_y[i] = np.nanmean(group)
        y = unique_y
        x = unique_x
    if len(x) < 2:
        raise ValueError(f"{name} 至少需要两个不同年龄点才能插值。")
    return x, y


def interpolate_no_extrapolation(
    ages,
    values,
    time_grid,
    *,
    name: str = "series",
    max_gap: Optional[float] = None,
) -> np.ndarray:
    """Interpolate in age space and return NaN outside the observed range.

    The grid may be increasing or decreasing; the returned array preserves its
    original order.  Silent edge-value extrapolation is deliberately avoided.
    When ``max_gap`` is provided, grid points lying strictly inside an interval
    between consecutive observed ages wider than ``max_gap`` return ``NaN``
    rather than linearly bridging a hiatus or large sampling gap.
    """
    x, y = prepare_interpolation(ages, values, name=name)
    grid = as_float_array(time_grid, "time_grid", ndim=1, allow_nan=False)
    if max_gap is not None:
        if (
            isinstance(max_gap, (bool, np.bool_))
            or not np.isscalar(max_gap)
            or not np.isfinite(max_gap)
            or float(max_gap) <= 0
        ):
            raise ValueError("max_gap 必须为正的有限数值或 None。")
        max_gap = float(max_gap)
    order = np.argsort(grid, kind="mergesort")
    sorted_grid = grid[order]
    out_sorted = np.interp(sorted_grid, x, y, left=np.nan, right=np.nan)
    if max_gap is not None:
        right_idx = np.searchsorted(x, sorted_grid, side="left")
        in_interior = (right_idx > 0) & (right_idx < len(x))
        # Exact hits on observed ages are never masked by a neighbouring gap.
        exact_hit = np.zeros(len(sorted_grid), dtype=bool)
        exact_hit[right_idx < len(x)] = sorted_grid[right_idx < len(x)] == x[right_idx[right_idx < len(x)]]
        check = in_interior & ~exact_hit
        if np.any(check):
            gaps = x[right_idx[check]] - x[right_idx[check] - 1]
            masked_positions = np.flatnonzero(check)[gaps > max_gap]
            out_sorted[masked_positions] = np.nan
    out = np.empty_like(out_sorted)
    out[order] = out_sorted
    return out


def normalize_weights(weights, n: int) -> np.ndarray:
    """Validate non-negative weights and normalize them to sum to one."""
    if n < 1:
        raise ValueError('At least one weighted observation is required.')
    if weights is None:
        return np.full(n, 1.0 / n)
    w = as_float_array(weights, "weights", ndim=1, allow_nan=False)
    if len(w) != n:
        raise ValueError(f"weights 长度必须为 {n}，实际为 {len(w)}。")
    if np.any(w < 0) or not np.isfinite(w.sum()) or w.sum() <= 0:
        raise ValueError("weights 必须非负且至少有一个正值。")
    return w / w.sum()


def weighted_nanmean(values, weights=None, axis: int = 0) -> np.ndarray:
    """Weighted mean that renormalizes weights independently at each position."""
    arr = as_float_array(values, "values", ndim=2)
    w = normalize_weights(weights, arr.shape[axis])
    if axis != 0:
        arr = np.moveaxis(arr, axis, 0)
    valid = np.isfinite(arr)
    numerator = np.nansum(np.where(valid, arr * w[:, None], 0.0), axis=0)
    denominator = np.sum(np.where(valid, w[:, None], 0.0), axis=0)
    return np.divide(numerator, denominator, out=np.full(arr.shape[1], np.nan), where=denominator > 0)


def get_rng(random_state=None) -> np.random.Generator:
    """Return a local generator without mutating NumPy's global RNG state."""
    if isinstance(random_state, np.random.Generator):
        return random_state
    return np.random.default_rng(random_state)


def validate_age_ensembles(age_ensembles, n_samples: int, name: str = "age_ensembles") -> np.ndarray:
    """Validate a shared age ensemble with shape ``(members, samples)``."""
    arr = as_float_array(age_ensembles, name, ndim=2, allow_nan=False)
    if arr.shape[1] != n_samples:
        raise ValueError(f"{name} 的第二维必须为 {n_samples}，实际为 {arr.shape[1]}。")
    if arr.shape[0] < 1:
        raise ValueError(f"{name} 至少需要一个成员。")
    differences = np.diff(arr, axis=1)
    monotonic = np.all(differences >= 0, axis=1) | np.all(differences <= 0, axis=1)
    if not np.all(monotonic):
        raise ValueError(f'{name} contains age reversals.')
    if n_samples > 1 and np.any(np.all(differences == 0, axis=1)):
        raise ValueError(f'{name} contains a member without distinct ages.')
    return arr


def finite_uncertainty_band(ensembles, percentiles=(5, 50, 95)) -> dict:
    """Compute per-bin quantiles and report how many members support each bin."""
    values = as_float_array(ensembles, 'ensembles', ndim=2)
    if len(percentiles) != 3 or not 0 <= percentiles[0] < percentiles[1] < percentiles[2] <= 100:
        raise ValueError('Specify three strictly ordered percentiles in [0, 100].')
    bands = np.full((3, values.shape[1]), np.nan)
    counts = np.isfinite(values).sum(axis=0)
    for index in np.flatnonzero(counts):
        column = values[:, index]
        bands[:, index] = np.percentile(column[np.isfinite(column)], percentiles)
    return {
        'lower': bands[0], 'median': bands[1], 'upper': bands[2],
        'percentiles': tuple(percentiles), 'valid_member_count': counts,
        'interval_type': 'ensemble_quantiles',
    }


def draw_chronology_indices(pools, rng, groups=None):
    """Draw independent posterior members across groups, shared members within one.

    An explicit group declares that posterior rows are jointly aligned. A pool
    can be None for a deterministic chronology, which is not drawn.
    """
    if groups is None:
        groups = list(range(len(pools)))
    if len(groups) != len(pools):
        raise ValueError('chronology_groups must contain one entry per record.')
    sizes, selected = {}, {}
    output = []
    for index, (pool, group) in enumerate(zip(pools, groups)):
        if pool is None:
            output.append(None)
            continue
        key = ('independent', index) if group is None else ('shared', group)
        try:
            old_size = sizes.setdefault(key, len(pool))
        except TypeError as exc:
            raise ValueError('chronology group identifiers must be hashable.') from exc
        if old_size != len(pool):
            raise ValueError('Shared chronology groups require matching posterior member counts.')
        if key not in selected:
            selected[key] = int(rng.integers(len(pool)))
        output.append(selected[key])
    return output

