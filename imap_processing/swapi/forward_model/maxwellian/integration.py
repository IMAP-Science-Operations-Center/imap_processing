"""Optimized code to integrate the Maxwellian VDF with the instrument response."""

from __future__ import annotations

import math
from typing import NamedTuple

import numba
import numpy as np
import numpy.typing as npt
from scipy.constants import Boltzmann

from imap_processing.swapi.forward_model.look_angles import (
    cartesian_flow_to_spherical_look,
)
from imap_processing.swapi.forward_model.response.azimuthal_transmission import (
    AzimuthalRegion,
    interpolate_azimuthal_transmission,
)
from imap_processing.swapi.forward_model.response.measurement_species_response import (
    MeasurementSpeciesResponse,
)
from imap_processing.swapi.forward_model.response.passband import (
    PASSBAND_MAX_SPEED_RATIO,
    PASSBAND_MIN_SPEED_RATIO,
    PassbandGrid,
    interpolate_passband,
    speed_ratio_range_at_elevation,
)

# integrate only up till this many times the thermal speed sigma
_INTEGRATION_SPEED_SIGMAS = 6.0
# integrate only up till this fraction of the peak as a function of angle
_INTEGRATION_ANGULAR_EPSILON = 1e-6
# number of azimuths at which the open-aperture integrand is scanned
_OA_SCAN_RESOLUTION = 64
# minimum thermal energy per charge (kT/q) in eV/e.
# below a certain temperature relative to the instrument's energy resolution, the count
# rates do not change. however, if it gets low enough, the numerical integration can
# break. therefore, we clamp it to this small number.
# this number was empirically found to be lower than the point where the temperature
# affects the count rates significantly, above the point where the numerical
# integration breaks down.
_MIN_THERMAL_ENERGY_PER_CHARGE = 1e-7


class _MaxwellianParams(NamedTuple):
    """Parameters for Maxwellian distribution used in the forward model."""

    density: float
    velocity_xyz: npt.NDArray[np.float64]
    bulk_speed: float
    # "thermal speed" floored at kT/q = _MIN_THERMAL_ENERGY_PER_CHARGE for cold beams
    speed_sigma: float
    # whether the floor on speed_sigma was applied
    temperature_below_floor: bool
    bulk_azimuth: float
    bulk_elevation: float


@numba.njit
def calculate_integral(
    density: float,
    temperature: float,
    velocity_xyz: npt.NDArray[np.float64],
    response: MeasurementSpeciesResponse,
) -> tuple[float, npt.NDArray[np.float64]]:
    """
    Compute the count rate and Jacobian for a single measurement.

    Parameters
    ----------
    density : float
        Number density in cm^-3.
    temperature : float
        Temperature in K.
    velocity_xyz : numpy.ndarray
        Bulk flow velocity in the SWAPI frame in km/s (3,).
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.

    Returns
    -------
    rate : float
        Ideal (pre-deadtime) coincidence rate in counts/s.
    jacobian_row : numpy.ndarray
        Derivatives of ``rate`` (5,) w.r.t. ln(density), ln(temperature) and the
        components of the velocity in the SWAPI frame.
    """
    bulk_speed = math.sqrt(np.sum(velocity_xyz**2))
    if not (
        0.0 <= density < math.inf
        and 0.0 <= temperature < math.inf
        and 0.0 <= bulk_speed < math.inf
    ):
        return math.nan, np.full(5, np.nan)
    _, bulk_azimuth, bulk_elevation = cartesian_flow_to_spherical_look(
        velocity_xyz[0], velocity_xyz[1], velocity_xyz[2]
    )
    thermal_energy_j = Boltzmann * temperature
    min_thermal_energy_j = _MIN_THERMAL_ENERGY_PER_CHARGE * response.charge_c
    params = _MaxwellianParams(
        density=density,
        velocity_xyz=velocity_xyz,
        bulk_speed=bulk_speed,
        speed_sigma=(
            math.sqrt(max(thermal_energy_j, min_thermal_energy_j) / response.mass_kg)
            / 1e3  # m/s -> km/s
        ),
        temperature_below_floor=thermal_energy_j < min_thermal_energy_j,
        bulk_azimuth=bulk_azimuth,
        bulk_elevation=bulk_elevation,
    )
    jacobian_row = np.zeros(5)
    if _speed_window_misses_passband(params, response):
        return 0.0, jacobian_row

    # converts the response integral to counts/s
    count_rate_factor = (
        response.adjusted_central_effective_area
        * params.density
        * (math.sqrt(2 * math.pi) * params.speed_sigma) ** -3
        * (math.pi / 180.0) ** 2
        * 1e5  # km -> cm
    )
    rate = 0.0

    # integrate sunglasses first
    sg_angular_rule = _angular_quadrature_rule(
        params, response, AzimuthalRegion.SUNGLASSES, response.sg_passband
    )
    if sg_angular_rule is not None:
        sg_integral, sg_jac = _integrate_region(
            params, response, response.sg_passband, sg_angular_rule
        )
        rate += sg_integral * count_rate_factor
        jacobian_row += sg_jac * count_rate_factor

    # threshold for skipping open aperture based on the sunglasses-only rate
    skip_below_threshold = max(0.1, 1e-3 * rate)

    # integrate open aperture
    for region in (
        AzimuthalRegion.OPEN_APERTURE_NEGATIVE,
        AzimuthalRegion.OPEN_APERTURE_POSITIVE,
    ):
        angular_rule = _angular_quadrature_rule(
            params, response, region, response.oa_passband
        )
        if angular_rule is not None:
            upper_bound = angular_rule.integral_upper_bound * count_rate_factor
            if upper_bound >= skip_below_threshold:
                region_integral, region_jac = _integrate_region(
                    params, response, response.oa_passband, angular_rule
                )
                rate += region_integral * count_rate_factor
                jacobian_row += region_jac * count_rate_factor
    if params.temperature_below_floor:
        jacobian_row[1] = 0.0
    return rate, jacobian_row


@numba.njit(fastmath=True)
def _integrate_region(
    params: _MaxwellianParams,
    response: MeasurementSpeciesResponse,
    passband: PassbandGrid,
    angular_rule: _AngularQuadratureRule,
) -> tuple[float, npt.NDArray[np.float64]]:
    """
    Compute response integral and Jacobian for one azimuthal region.

    Parameters
    ----------
    params : _MaxwellianParams
        Model parameters.
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.
    passband : PassbandGrid
        Passband for the region.
    angular_rule : _AngularQuadratureRule
        Angular quadrature rule for the region.

    Returns
    -------
    rate_sum : float
        Unnormalized coincidence rate integral [(km/s)^4 deg^2].
    jacobian_row : numpy.ndarray
        Unnormalized derivatives  (5,) of coincidence rate w.r.t. ln(density),
        ln(temperature) and the components of the velocity in the SWAPI frame.
    """
    bulk_x = params.velocity_xyz[0]
    bulk_y = params.velocity_xyz[1]
    bulk_z = params.velocity_xyz[2]
    bulk_speed = params.bulk_speed
    speed_sigma = params.speed_sigma
    bulk_speed_squared = bulk_speed**2
    inverse_two_thermal_speed_squared = 1.0 / (2 * speed_sigma**2)
    n_azimuth = angular_rule.azimuth_points.shape[0]

    azimuth_transmission = np.empty(n_azimuth)
    for i_azimuth in range(n_azimuth):
        azimuth_transmission[i_azimuth] = interpolate_azimuthal_transmission(
            response.azimuthal_transmission,
            angular_rule.azimuth_points[i_azimuth],
        )
    azimuth_radians = np.radians(angular_rule.azimuth_points)
    sin_azimuth = np.sin(azimuth_radians)
    cos_azimuth = np.cos(azimuth_radians)
    elevation_radians = np.radians(angular_rule.elevation_points)
    sin_elevation = np.sin(elevation_radians)
    cos_elevation_points = np.cos(elevation_radians)

    rate_sum = 0.0
    log_temperature_sum = 0.0
    direction_speed_sum_x = 0.0
    direction_speed_sum_y = 0.0
    direction_speed_sum_z = 0.0
    for i_elevation in range(angular_rule.elevation_points.shape[0]):
        speed_rule = _speed_quadrature_rule(
            params,
            response,
            passband,
            angular_rule.elevation_points[i_elevation],
        )
        if speed_rule is None:
            continue

        cos_elevation = cos_elevation_points[i_elevation]
        elevation_weight = angular_rule.elevation_weights[i_elevation] * cos_elevation
        direction_z = -sin_elevation[i_elevation]
        for i_azimuth in range(n_azimuth):
            direction_x = -cos_elevation * sin_azimuth[i_azimuth]
            direction_y = -cos_elevation * cos_azimuth[i_azimuth]

            velocity_along_direction = (
                direction_x * bulk_x + direction_y * bulk_y + direction_z * bulk_z
            )

            rate_integral = 0.0
            log_temperature_jacobian_integral = 0.0
            velocity_along_direction_integral = 0.0
            for i_speed in range(speed_rule.points.shape[0]):
                speed = speed_rule.points[i_speed]
                exponent = (
                    speed**2 + bulk_speed_squared - 2 * speed * velocity_along_direction
                ) * inverse_two_thermal_speed_squared
                weighted_integrand = (
                    speed_rule.weights[i_speed]
                    * speed_rule.speed_cubed_times_passband[i_speed]
                    * math.exp(-exponent)
                )
                rate_integral += weighted_integrand

                log_temperature_jacobian_integral += weighted_integrand * exponent
                velocity_along_direction_integral += weighted_integrand * speed

            angular_weight = (
                elevation_weight
                * angular_rule.azimuth_weights[i_azimuth]
                * azimuth_transmission[i_azimuth]
            )
            rate_sum += angular_weight * rate_integral
            log_temperature_sum += angular_weight * log_temperature_jacobian_integral
            speed_weight = angular_weight * velocity_along_direction_integral
            direction_speed_sum_x += speed_weight * direction_x
            direction_speed_sum_y += speed_weight * direction_y
            direction_speed_sum_z += speed_weight * direction_z

    jacobian = np.empty(5)
    jacobian[0] = rate_sum
    jacobian[1] = log_temperature_sum - 1.5 * rate_sum
    jacobian[2] = (direction_speed_sum_x - bulk_x * rate_sum) / speed_sigma**2
    jacobian[3] = (direction_speed_sum_y - bulk_y * rate_sum) / speed_sigma**2
    jacobian[4] = (direction_speed_sum_z - bulk_z * rate_sum) / speed_sigma**2

    return rate_sum, jacobian


class _AngularQuadratureRule(NamedTuple):
    """
    Elevation and azimuth [degrees] integration points and weights.

    Attributes
    ----------
    elevation_points : numpy.ndarray
        Elevation quadrature points [degrees].
    elevation_weights : numpy.ndarray
        Elevation quadrature weights.
    azimuth_points : numpy.ndarray
        Azimuth quadrature points [degrees].
    azimuth_weights : numpy.ndarray
        Azimuth quadrature weights.
    integral_upper_bound : float
        Heuristic upper bound for the response integral.
    """

    elevation_points: npt.NDArray[np.float64]
    elevation_weights: npt.NDArray[np.float64]
    azimuth_points: npt.NDArray[np.float64]
    azimuth_weights: npt.NDArray[np.float64]
    integral_upper_bound: float


class _SpeedQuadratureRule(NamedTuple):
    """Speed [km/s] integration points and weights."""

    points: npt.NDArray[np.float64]
    weights: npt.NDArray[np.float64]
    speed_cubed_times_passband: npt.NDArray[np.float64]


@numba.njit
def _speed_window_misses_passband(
    params: _MaxwellianParams, response: MeasurementSpeciesResponse
) -> bool:
    """
    Check whether the distribution is out of range entirely for a particular ESA step.

    Based on the bulk speed and ``n_sigma * sigma`` thermal width, determines if
    there is overlap with the ESA step's conservative passband range
    ``[0.9 v_0, 1.1 v_0]``.
    This is separate from the per-elevation speed range of the passband, which is
    narrower.

    Parameters
    ----------
    params : _MaxwellianParams
        Model parameters.
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.

    Returns
    -------
    bool
        True if the speed window does not overlap the conservative passband range.
    """
    half_width = _INTEGRATION_SPEED_SIGMAS * params.speed_sigma
    sw_window_lo = params.bulk_speed - half_width
    sw_window_hi = params.bulk_speed + half_width

    central_speed = response.central_speed
    passband_lo = central_speed * PASSBAND_MIN_SPEED_RATIO
    passband_hi = central_speed * PASSBAND_MAX_SPEED_RATIO
    return bool(sw_window_hi < passband_lo or sw_window_lo > passband_hi)


@numba.njit
def _angular_quadrature_rule(
    params: _MaxwellianParams,
    response: MeasurementSpeciesResponse,
    region: AzimuthalRegion,
    passband: PassbandGrid,
) -> _AngularQuadratureRule | None:
    """
    Compute the angular quadrature rule for a particular region.

    Returns None if the integration window for this region is empty.

    Parameters
    ----------
    params : _MaxwellianParams
        Model parameters.
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.
    region : AzimuthalRegion
        Azimuthal region to integrate over.
    passband : PassbandGrid
        Passband for ``region``.

    Returns
    -------
    _AngularQuadratureRule or None
        Angular quadrature rule, or None if the integration should be skipped.
    """
    window = _angular_limits(params, response, region, passband)
    min_el, max_el, min_az, max_az = window
    if max_el <= min_el or max_az <= min_az:
        return None

    integral_upper_bound = math.inf
    if region != AzimuthalRegion.SUNGLASSES:
        oa_azimuths, oa_integrand = _trim_open_aperture(params, response, window)
        min_az, max_az = oa_azimuths[0], oa_azimuths[-1]
        if max_az <= min_az:
            return None
        integral_upper_bound = _oa_integral_upper_bound(
            response, window, oa_azimuths, oa_integrand
        )

    elevation_points, elevation_weights = _rescale(
        _GL_NODES_ELEVATION, _GL_WEIGHTS_ELEVATION, min_el, max_el
    )
    azimuth_points, azimuth_weights = _rescale(
        _GL_NODES_AZIMUTH, _GL_WEIGHTS_AZIMUTH, min_az, max_az
    )
    return _AngularQuadratureRule(
        elevation_points=elevation_points,
        elevation_weights=elevation_weights,
        azimuth_points=azimuth_points,
        azimuth_weights=azimuth_weights,
        integral_upper_bound=integral_upper_bound,
    )


@numba.njit
def _speed_quadrature_rule(
    params: _MaxwellianParams,
    response: MeasurementSpeciesResponse,
    passband: PassbandGrid,
    elevation: float,
) -> _SpeedQuadratureRule | None:
    """
    Compute the speed quadrature rule for a particular region and elevation.

    Returns None if the elevation should be skipped for this region.

    Parameters
    ----------
    params : _MaxwellianParams
        Model parameters.
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.
    passband : PassbandGrid
        Passband for the region (sunglasses or open aperture).
    elevation : float
        Elevation angle [degrees].

    Returns
    -------
    _SpeedQuadratureRule or None
        Speed quadrature rule, or None if the integration should be skipped.
    """
    central_speed = response.central_speed

    ratio_range = speed_ratio_range_at_elevation(passband, elevation)
    if ratio_range is None:
        return None
    ratio_lo, ratio_hi = ratio_range
    passband_lo = central_speed * ratio_lo
    passband_hi = central_speed * ratio_hi
    half_width = _INTEGRATION_SPEED_SIGMAS * params.speed_sigma
    min_speed = max(params.bulk_speed - half_width, passband_lo)
    max_speed = min(params.bulk_speed + half_width, passband_hi)
    if max_speed <= min_speed:
        return None

    points, weights = _rescale(_GL_NODES_SPEED, _GL_WEIGHTS_SPEED, min_speed, max_speed)

    speed_cubed_times_passband = np.empty_like(points)
    for i, v in enumerate(points):
        speed_cubed_times_passband[i] = v**3 * interpolate_passband(
            passband, elevation, v / central_speed
        )

    return _SpeedQuadratureRule(points, weights, speed_cubed_times_passband)


# Gauss-Legendre quadrature with fixed numbers of integration points,
# variable integration limits.
_GL_NODES_ELEVATION, _GL_WEIGHTS_ELEVATION = np.polynomial.legendre.leggauss(21)
_GL_NODES_AZIMUTH, _GL_WEIGHTS_AZIMUTH = np.polynomial.legendre.leggauss(21)
_GL_NODES_SPEED, _GL_WEIGHTS_SPEED = np.polynomial.legendre.leggauss(15)


@numba.njit
def _rescale(
    nodes: npt.NDArray[np.float64],
    weights: npt.NDArray[np.float64],
    lower: float,
    upper: float,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Scale the Gauss-Legendre quadrature rule for the integration limits.

    Parameters
    ----------
    nodes : numpy.ndarray
        Gauss-Legendre nodes on [-1, 1].
    weights : numpy.ndarray
        Gauss-Legendre weights on [-1, 1].
    lower : float
        Lower integration limit.
    upper : float
        Upper integration limit.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Nodes and weights rescaled to [lower, upper].
    """
    half = 0.5 * (upper - lower)
    mid = 0.5 * (upper + lower)
    return mid + half * nodes, half * weights


class _AngularWindow(NamedTuple):
    """Elevation and azimuth [degrees] integration limits."""

    min_elevation: float
    max_elevation: float
    min_azimuth: float
    max_azimuth: float


@numba.njit
def _angular_limits(
    params: _MaxwellianParams,
    response: MeasurementSpeciesResponse,
    region: AzimuthalRegion,
    passband: PassbandGrid,
) -> _AngularWindow:
    """
    Compute the angular integration limits.

    Accounts for the thermal width of the distribution and the instrument response for
    the given region. The window is the bulk direction +/- the half-width of the cone
    [degrees] beyond which the VDF falls below ``epsilon`` of its peak.

    Parameters
    ----------
    params : _MaxwellianParams
        Model parameters.
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.
    region : AzimuthalRegion
        Azimuthal region to integrate over.
    passband : PassbandGrid
        Passband for ``region``.

    Returns
    -------
    _AngularWindow
        Angular integration range [degrees].
    """
    el_lo, el_hi = passband.elevation_range
    az_lo, az_hi = region.value

    speed_product = response.central_speed * params.bulk_speed
    log_epsilon_speed = params.speed_sigma**2 * np.log(_INTEGRATION_ANGULAR_EPSILON)
    if 2 * speed_product <= -log_epsilon_speed:
        # edge case handling for 0 bulk speed:
        # the VDF along the passband-center speed shell falls off with angle
        # from the bulk direction as exp(v0*u*(cos(theta) - 1) / sigma^2)
        # if no cosine angle can reach that, then don't bother cropping
        # avoids speed_product -> 0 limit
        return _AngularWindow(el_lo, el_hi, az_lo, az_hi)

    cos_theta = log_epsilon_speed / speed_product + 1
    half_width = float(np.degrees(np.arccos(min(max(cos_theta, -1.0), 1.0))))
    return _AngularWindow(
        min_elevation=min(max(params.bulk_elevation - half_width, el_lo), el_hi),
        max_elevation=min(max(params.bulk_elevation + half_width, el_lo), el_hi),
        min_azimuth=min(max(params.bulk_azimuth - half_width, az_lo), az_hi),
        max_azimuth=min(max(params.bulk_azimuth + half_width, az_lo), az_hi),
    )


@numba.njit
def _trim_open_aperture(
    params: _MaxwellianParams,
    response: MeasurementSpeciesResponse,
    window: _AngularWindow,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the azimuthal integration range for the open aperture.

    Estimates the integrand over a range of azimuth angles and trims to the angular
    epsilon relative to the peak within the window. The integrand is evaluated at the
    bulk elevation clamped to the window's elevation range.

    Parameters
    ----------
    params : _MaxwellianParams
        Model parameters.
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.
    window : _AngularWindow
        Untrimmed angular integration window.

    Returns
    -------
    azimuths : numpy.ndarray
        Azimuth points.
    approximate_integrand : numpy.ndarray
        Approximate integrand at ``azimuths``.
    """
    scan_elevation = min(
        max(params.bulk_elevation, window.min_elevation), window.max_elevation
    )
    scan_azimuths = np.linspace(
        window.min_azimuth, window.max_azimuth, _OA_SCAN_RESOLUTION
    )
    approximate_integrand = _evaluate_oa_integrand_along_azimuth(
        params, response, scan_azimuths, scan_elevation
    )

    threshold = _INTEGRATION_ANGULAR_EPSILON * np.max(approximate_integrand)
    n = approximate_integrand.shape[0]
    lower_index = 0
    for i in range(n):
        if approximate_integrand[i] > threshold:
            lower_index = max(i - 1, 0)
            break
    upper_index = n - 1
    for i in range(n - 1, -1, -1):
        if approximate_integrand[i] > threshold:
            upper_index = min(i + 1, n - 1)
            break

    return (
        scan_azimuths[lower_index : upper_index + 1],
        approximate_integrand[lower_index : upper_index + 1],
    )


@numba.njit
def _evaluate_oa_integrand_along_azimuth(
    params: _MaxwellianParams,
    response: MeasurementSpeciesResponse,
    scan_azimuths: npt.NDArray[np.float64],
    scan_elevation: float,
) -> npt.NDArray[np.float64]:
    """
    Compute the approximate integrand as a function of azimuth.

    Parameters
    ----------
    params : _MaxwellianParams
        Model parameters.
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.
    scan_azimuths : numpy.ndarray
        Azimuths [degrees] at which to evaluate the integrand.
    scan_elevation : float
        Elevation [degrees] at which to evaluate the integrand.

    Returns
    -------
    numpy.ndarray
        Approximate response integral.
    """
    central_speed = response.central_speed
    bulk_speed = params.bulk_speed
    speed_sigma = params.speed_sigma
    bulk_az = params.bulk_azimuth
    bulk_el = params.bulk_elevation

    sin_bulk_el = math.sin(np.radians(bulk_el))
    cos_bulk_el = math.cos(np.radians(bulk_el))
    sin_scan_el = math.sin(np.radians(scan_elevation))
    cos_scan_el = math.cos(np.radians(scan_elevation))
    cos_view_to_bulk = sin_bulk_el * sin_scan_el + cos_bulk_el * cos_scan_el * np.cos(
        np.radians(scan_azimuths - bulk_az)
    )

    # to handle edge case of extremely cold beam at large deflection angle:
    # evaluate at the speed in the conservative passband (0.9, 1.1)v_0
    # closest to the beam, not at v_0 as the L3a code does, so a beam that is many sigma
    # from v_0 but still inside the passband is not trimmed or skipped
    scan_speed = np.minimum(
        np.maximum(
            bulk_speed * cos_view_to_bulk, PASSBAND_MIN_SPEED_RATIO * central_speed
        ),
        PASSBAND_MAX_SPEED_RATIO * central_speed,
    )
    delta_v_sq = (
        scan_speed**2 + bulk_speed**2 - 2.0 * scan_speed * bulk_speed * cos_view_to_bulk
    )
    integrand = np.exp(-delta_v_sq / (2.0 * speed_sigma**2))

    for i in range(scan_azimuths.shape[0]):
        integrand[i] *= interpolate_azimuthal_transmission(
            response.azimuthal_transmission,
            scan_azimuths[i],
        )

    return integrand


@numba.njit
def _oa_integral_upper_bound(
    response: MeasurementSpeciesResponse,
    window: _AngularWindow,
    azimuths: npt.NDArray[np.float64],
    approximate_integrand: npt.NDArray[np.float64],
) -> float:
    """
    Heuristic upper-bound estimate of the open aperture response integral.

    Parameters
    ----------
    response : MeasurementSpeciesResponse
        Instrument response for the measurement.
    window : _AngularWindow
        Elevation and azimuth integration limits [degrees].
    azimuths : numpy.ndarray
        Azimuths [degrees] of the trimmed open aperture range.
    approximate_integrand : numpy.ndarray
        Approximate integrand at ``azimuths``.

    Returns
    -------
    float
        Estimated upper bound on the open aperture response integral.
    """
    transmission_az_integral = np.trapezoid(approximate_integrand, x=azimuths)
    central_speed = response.central_speed
    delta_theta_deg = window.max_elevation - window.min_elevation
    ratio_range = speed_ratio_range_at_elevation(response.oa_passband, 0.0)
    if ratio_range is None:
        raise RuntimeError("OA passband has no speed ratio range at 0 elevation")
    ratio_lo, ratio_hi = ratio_range
    delta_v = central_speed * (ratio_hi - ratio_lo)
    return float(
        central_speed**3 * delta_theta_deg * delta_v * transmission_az_integral
    )
