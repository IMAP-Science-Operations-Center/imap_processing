"""Energy-angle passband for SWAPI at a fixed ESA voltage."""

from __future__ import annotations

from typing import NamedTuple

import numba
import numpy as np
import numpy.typing as npt
import xarray as xr

# conservative range of v/v_0 outside of which the passband is definitely zero
PASSBAND_MIN_SPEED_RATIO = 0.9
PASSBAND_MAX_SPEED_RATIO = 1.1
# speed-ratio spacing of the uniform passband grid
PASSBAND_SPEED_RATIO_SPACING = 0.002
# elevation range and spacing of the uniform passband grid in degrees
PASSBAND_MIN_ELEVATION = -15.0
PASSBAND_MAX_ELEVATION = 15.0
PASSBAND_ELEVATION_SPACING = 0.5
# integration contour relative to the passband's maximum
PASSBAND_CONTOUR_THRESHOLD = 1e-2


class PassbandGrid(NamedTuple):
    """
    Energy-angle passband for SWAPI at a fixed ESA voltage for a particular aperture.

    Stores the interpolated values for a given ``V`` and ``region(phi)`` in addition
    to an integration contour of 1% relative to the maximum value.

    ``speed_ratio_spans`` holds, for each elevation row, the (lowest, highest)
    speed-ratio contour values on that row, shape (n_elevation, 2). Rows that are
    entirely below the contour threshold are NaN.
    """

    min_elevation: float
    elevation_spacing: float
    min_speed_ratio: float
    speed_ratio_spacing: float
    values: npt.NDArray[np.float64]
    speed_ratio_spans: npt.NDArray[np.float64]
    elevation_range: tuple[float, float]

    @classmethod
    def from_values(cls, raw_values: xr.DataArray) -> PassbandGrid:
        """
        Construct PassbandGrid object from unnormalized values.

        Handles interpolation, normalization, and computing the integration contours.

        Parameters
        ----------
        raw_values : xarray.DataArray
            Unnormalized passband values with dimensions and coordinates
            ``elevation`` [degrees] and ``speed_ratio``.

        Returns
        -------
        PassbandGrid
            Processed passband object.

        Raises
        ------
        ValueError
            If a problem is identified with the input values.
        """
        grid_elevations = np.linspace(
            PASSBAND_MIN_ELEVATION,
            PASSBAND_MAX_ELEVATION,
            round(
                (PASSBAND_MAX_ELEVATION - PASSBAND_MIN_ELEVATION)
                / PASSBAND_ELEVATION_SPACING
            )
            + 1,
        )
        grid_speed_ratios = np.linspace(
            PASSBAND_MIN_SPEED_RATIO,
            PASSBAND_MAX_SPEED_RATIO,
            round(
                (PASSBAND_MAX_SPEED_RATIO - PASSBAND_MIN_SPEED_RATIO)
                / PASSBAND_SPEED_RATIO_SPACING
            )
            + 1,
        )
        grid = (
            raw_values
            # sort first bc interp assumed sorted values
            .sortby(["elevation", "speed_ratio"])
            .interp(
                elevation=grid_elevations,
                speed_ratio=grid_speed_ratios,
                kwargs={"fill_value": 0.0},
            )
            .transpose("elevation", "speed_ratio")
        )

        center_value = float(grid.interp(elevation=0.0, speed_ratio=1.0))
        if not (np.isfinite(center_value) and center_value > 0):
            raise ValueError(
                f"Passband must be positive and finite at its center, not "
                f"{center_value}."
            )
        # ensure consistent numba type: array(float64, 2d, C)
        normalized_values = np.ascontiguousarray(grid.values / center_value)

        cutoff = PASSBAND_CONTOUR_THRESHOLD * float(normalized_values.max())
        elevation_range = _span_above(
            grid_elevations, normalized_values.max(axis=1), cutoff
        )
        if elevation_range is None:
            raise ValueError("Passband contour could not be identified.")

        # an array rather than a numba typed Dict, which would be clearer,
        # because a typed Dict inside the NamedTuple makes handing each passband to
        # numba ~10x slower
        speed_ratio_spans = np.full((normalized_values.shape[0], 2), np.nan)
        for i, row in enumerate(normalized_values):
            span = _span_above(grid_speed_ratios, row, cutoff)
            if span is not None:
                speed_ratio_spans[i] = span
        return cls(
            min_elevation=float(grid_elevations[0]),
            elevation_spacing=float(grid_elevations[1] - grid_elevations[0]),
            min_speed_ratio=float(grid_speed_ratios[0]),
            speed_ratio_spacing=float(grid_speed_ratios[1] - grid_speed_ratios[0]),
            values=normalized_values,
            speed_ratio_spans=speed_ratio_spans,
            elevation_range=elevation_range,
        )


@numba.njit
def interpolate_passband(
    passband: PassbandGrid, elevation: float, speed_ratio: float
) -> float:
    """
    Interpolate the passband values to a particular point.

    Parameters
    ----------
    passband : PassbandGrid
        The passband to be interpolated.
    elevation : float
        Look direction elevation angle in degrees.
    speed_ratio : float
        Ratio of particle speed to passband central speed.

    Returns
    -------
    float
        The passband value at the specified point.
    """
    values = passband.values
    i_float = (elevation - passband.min_elevation) / passband.elevation_spacing
    if i_float < 0 or i_float + 1 >= values.shape[0]:
        return 0.0
    j_float = (speed_ratio - passband.min_speed_ratio) / passband.speed_ratio_spacing
    if j_float < 0 or j_float + 1 >= values.shape[1]:
        return 0.0

    i_lower = int(i_float)
    i_upper = i_lower + 1
    i_weight = i_float - i_lower
    j_lower = int(j_float)
    j_upper = j_lower + 1
    j_weight = j_float - j_lower

    return (1 - i_weight) * (
        (1 - j_weight) * values[i_lower, j_lower] + j_weight * values[i_lower, j_upper]
    ) + i_weight * (
        (1 - j_weight) * values[i_upper, j_lower] + j_weight * values[i_upper, j_upper]
    )


@numba.njit
def speed_ratio_range_at_elevation(
    passband: PassbandGrid, elevation: float
) -> tuple[float, float] | None:
    """
    Compute the speed ratio integration limits for a particular elevation angle.

    This is the passband's integration contour at elevation ``theta``: the speed-ratio
    limits ``[r_min(theta), r_max(theta)]``, where speed ratio is ``v/v_0`` and ``v_0``
    is the passband-center speed. Between grid rows, the limits are the envelope of the
    two neighbouring rows.

    Parameters
    ----------
    passband : PassbandGrid
        The passband.
    elevation : float
        Look direction elevation angle in degrees.

    Returns
    -------
    tuple of (float, float) or None
        (r_min, r_max) speed ratios bounding the contour; None if out of range.
    """
    min_elevation, max_elevation = passband.elevation_range
    if elevation < min_elevation or elevation > max_elevation:
        return None

    spans = passband.speed_ratio_spans
    lower_row = int(
        np.floor((elevation - passband.min_elevation) / passband.elevation_spacing)
    )
    upper_row = lower_row + 1

    n_rows = spans.shape[0]
    has_lower = 0 <= lower_row < n_rows and not np.isnan(spans[lower_row, 0])
    has_upper = 0 <= upper_row < n_rows and not np.isnan(spans[upper_row, 0])
    if not has_lower and not has_upper:
        return None
    if not has_lower:
        return spans[upper_row, 0], spans[upper_row, 1]
    if not has_upper:
        return spans[lower_row, 0], spans[lower_row, 1]
    return (
        min(spans[lower_row, 0], spans[upper_row, 0]),
        max(spans[lower_row, 1], spans[upper_row, 1]),
    )


def _span_above(
    x: npt.NDArray[np.float64], y: npt.NDArray[np.float64], cutoff: float
) -> tuple[float, float] | None:
    """
    Use interpolation to identify where a sampled curve first and last crosses a cutoff.

    The returned values are the linearly interpolated first and last crossings.
    If ``y`` starts (ends) at or above ``cutoff`` for the lower (upper) bound, then
    the first (last) value of ``x`` is returned. If ``y`` never reaches ``cutoff``, then
    None is returned.

    Parameters
    ----------
    x : numpy.ndarray
        Abscissae.
    y : numpy.ndarray
        Ordinates.
    cutoff : float
        Level of the crossings.

    Returns
    -------
    tuple of (float, float) or None
        First and last crossings, or None if there is no crossing.
    """
    above = np.flatnonzero(y >= cutoff)
    if above.size == 0:
        return None
    first, last = int(above[0]), int(above[-1])

    if first == 0:
        lower = x[0]
    else:
        # np.interp needs xp (here y) to be increasing
        # y necessarily increases from first - 1 to first
        lower = np.interp(cutoff, y[[first - 1, first]], x[[first - 1, first]])

    if last == len(y) - 1:
        upper = x[-1]
    else:
        # np.interp needs xp (here y) to be increasing
        # reverse order since y necessarily decreases from last to last + 1
        upper = np.interp(cutoff, y[[last + 1, last]], x[[last + 1, last]])

    return float(lower), float(upper)
