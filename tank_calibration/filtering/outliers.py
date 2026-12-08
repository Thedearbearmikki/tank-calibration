"""
Point cloud filtering for vertical tank scans.

A raw scan contains, besides the tank wall, points from the roof, the
bottom, stairs, pipes and neighbouring objects. Such points distort the
axis, the tilt and the radius. This module removes them iteratively:

1. Fit the tank axis on the currently accepted points.
2. Transform all points into the tank frame.
3. For every horizontal slice compute the radial residual of each point
   relative to the slice's median radius.
4. Reject points whose residual exceeds a robust threshold
   (k * 1.4826 * MAD, but not less than ``min_tolerance``).
   The lower bound protects real wall deformations, which must remain
   in the calibration.
5. Repeat until the set of accepted points stops changing.

Rejection is done on the whole cloud at every iteration, so a point
rejected early because of a bad initial axis can come back once the axis
is refined.

Author: tank-calibration project
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from ..geometry.axis import TankAxis, compute_tank_axis
from ..geometry.transform import transform_to_tank_frame


# =========================
# Data structures
# =========================

@dataclass
class FilterResult:
    """
    Result of tank point filtering.

    Attributes
    ----------
    mask : np.ndarray
        Boolean mask over the input points, True for accepted wall points
    axis : TankAxis
        Tank axis fitted on accepted points
    points_tank : np.ndarray
        All input points in the final tank frame, shape (N, 3)
    threshold : float
        Final rejection threshold for radial residuals (meters)
    n_iterations : int
        Number of iterations performed
    history : list of int
        Number of accepted points after each iteration
    """
    mask: np.ndarray
    axis: TankAxis
    points_tank: np.ndarray
    threshold: float
    n_iterations: int
    history: List[int] = field(default_factory=list)

    @property
    def n_accepted(self) -> int:
        return int(self.mask.sum())

    @property
    def n_rejected(self) -> int:
        return int((~self.mask).sum())


# =========================
# Helpers
# =========================

def clip_by_height(
    points: np.ndarray,
    z_min: Optional[float] = None,
    z_max: Optional[float] = None,
) -> np.ndarray:
    """
    Boolean mask of points with z_min <= Z <= z_max.

    Bounds that are None are not applied. Use it in the tank frame to cut
    off the bottom and the roof, or in the scanner frame to cut off the
    ground.
    """
    mask = np.ones(points.shape[0], dtype=bool)
    if z_min is not None:
        mask &= points[:, 2] >= z_min
    if z_max is not None:
        mask &= points[:, 2] <= z_max
    return mask


def radial_residuals_by_slice(
    points_tank: np.ndarray,
    reference_mask: np.ndarray,
    dz: float,
    min_slice_points: int = 10,
) -> np.ndarray:
    """
    Radial residual of every point relative to its slice's median radius.

    The median radius of each slice is computed from ``reference_mask``
    points only. Slices with fewer than ``min_slice_points`` reference
    points (roof, bottom, isolated points) take the radius of the nearest
    well-populated slice, so a lone point cannot accept itself.

    Parameters
    ----------
    points_tank : np.ndarray
        Points in tank frame, shape (N, 3)
    reference_mask : np.ndarray
        Points used to estimate slice radii, shape (N,)
    dz : float
        Slice thickness (meters)
    min_slice_points : int, optional
        Minimum reference points for a slice to have its own radius

    Returns
    -------
    np.ndarray
        Residuals r - r_slice, shape (N,)
    """
    r = np.hypot(points_tank[:, 0], points_tank[:, 1])
    z = points_tank[:, 2]

    z0 = z.min()
    idx = np.floor((z - z0) / dz).astype(int)

    good_idx = []
    good_r = []
    for i in np.unique(idx[reference_mask]):
        ref = (idx == i) & reference_mask
        if ref.sum() >= min_slice_points:
            good_idx.append(i)
            good_r.append(np.median(r[ref]))

    if not good_idx:
        return r - np.median(r[reference_mask])

    good_idx = np.asarray(good_idx)
    good_r = np.asarray(good_r)

    # Nearest well-populated slice for every point
    nearest = np.abs(idx[:, None] - good_idx[None, :]).argmin(axis=1)
    return r - good_r[nearest]


def robust_threshold(
    residuals: np.ndarray,
    k: float = 3.0,
    min_tolerance: float = 0.02,
) -> float:
    """
    Robust rejection threshold: max(k * sigma_MAD, min_tolerance).

    sigma_MAD = 1.4826 * median(|res - median(res)|) is a sigma estimate
    that is not affected by a minority of outliers.
    """
    med = np.median(residuals)
    sigma = 1.4826 * np.median(np.abs(residuals - med))
    return float(max(k * sigma, min_tolerance))


# =========================
# Public API
# =========================

def filter_tank_points(
    points: np.ndarray,
    k: float = 3.0,
    min_tolerance: float = 0.05,
    dz: float = 1.0,
    max_iterations: int = 10,
    min_points_per_slice: int = 10,
    z_min_tank: Optional[float] = None,
    z_max_tank: Optional[float] = None,
) -> FilterResult:
    """
    Iteratively separate tank wall points from outliers.

    Parameters
    ----------
    points : np.ndarray
        Raw point cloud (service points already removed), shape (N, 3)
    k : float, optional
        Rejection threshold in robust sigmas, default 3
    min_tolerance : float, optional
        Lower bound of the threshold (meters), default 0.05. Real wall
        deviations (dents, bulges, belt steps) up to this value are kept:
        they are part of the tank geometry and must stay in the
        calibration. On the example scan wall residuals stay within
        4.4 cm, while stairs and nearby objects start from 5.6 cm.
    dz : float, optional
        Slice thickness (meters), default 1.0. Tuned for tachymeter
        surveys (1000-1500 points per tank); use ~0.3 for dense laser
        scans.
    max_iterations : int, optional
        Iteration limit, default 10
    min_points_per_slice : int, optional
        Passed to axis fitting, default 10
    z_min_tank, z_max_tank : float, optional
        Height limits in the tank frame (Z measured along the axis from
        the axis' mean point). Points outside are always rejected.

    Returns
    -------
    FilterResult
    """
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError("points must have shape (N, 3)")

    mask = np.ones(points.shape[0], dtype=bool)
    history: List[int] = []
    threshold = float("inf")
    axis = None
    points_tank = None

    for iteration in range(1, max_iterations + 1):
        axis = compute_tank_axis(
            points[mask],
            dz=dz,
            min_points_per_slice=min_points_per_slice,
            robust=True,
        )
        points_tank, _ = transform_to_tank_frame(points, axis)

        residuals = radial_residuals_by_slice(points_tank, mask, dz)
        threshold = robust_threshold(residuals[mask], k, min_tolerance)

        new_mask = np.abs(residuals) <= threshold
        new_mask &= clip_by_height(points_tank, z_min_tank, z_max_tank)

        history.append(int(new_mask.sum()))

        if np.array_equal(new_mask, mask):
            break
        mask = new_mask

    # Final axis on the final mask
    axis = compute_tank_axis(
        points[mask],
        dz=dz,
        min_points_per_slice=min_points_per_slice,
        robust=True,
    )
    points_tank, _ = transform_to_tank_frame(points, axis)

    return FilterResult(
        mask=mask,
        axis=axis,
        points_tank=points_tank,
        threshold=threshold,
        n_iterations=iteration,
        history=history,
    )
