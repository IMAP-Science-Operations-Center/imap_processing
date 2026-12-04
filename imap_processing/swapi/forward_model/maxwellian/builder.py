"""Build the SWAPI forward model of a Maxwellian for a set of measurements."""

from __future__ import annotations

from typing import Protocol

import numba
import numpy as np
import numpy.typing as npt
from numba.typed import List as NumbaList

from imap_processing.swapi.constants import Species
from imap_processing.swapi.forward_model.maxwellian.integration import (
    calculate_integral,
)
from imap_processing.swapi.forward_model.response.calibration import (
    SwapiResponseCalibration,
)
from imap_processing.swapi.forward_model.response.measurement_species_response import (
    MeasurementSpeciesResponse,
    passband_center_speed,
)


class MaxwellianModel(Protocol):
    """
    SWAPI forward model of a Maxwellian for a fixed set of measurements.

    This Protocol serves as a type hint for the callable returned by
    ``maxwellian_model(...)``.
    """

    def __call__(
        self,
        density: float,
        temperature: float,
        velocity_inertial_sc: npt.ArrayLike,
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Compute the ideal count rates and their Jacobian.

        Parameters
        ----------
        density : float
            Number density in cm^-3.
        temperature : float
            Temperature in K.
        velocity_inertial_sc : numpy.ndarray
            Bulk flow velocity relative to the spacecraft in the inertial frame in
            km/s (3,).

        Returns
        -------
        rates : numpy.ndarray
            Ideal (pre-deadtime) coincidence rates in counts/s (n,).
        jacobian : numpy.ndarray
            Derivatives of ``rates`` (n, 5) w.r.t. ln(density), ln(temperature)
            and the components of velocity_inertial_sc.
        """
        ...


def maxwellian_model(
    esa_voltages: npt.ArrayLike,
    epochs: npt.ArrayLike,
    species: Species,
    inertial_to_swapi: npt.ArrayLike,
    *,
    calibration: SwapiResponseCalibration,
) -> MaxwellianModel:
    """
    Build the SWAPI forward model of a Maxwellian for a set of measurements.

    Parameters
    ----------
    esa_voltages : numpy.ndarray
        ESA voltage magnitude (in volts) for each measurement (n,).
    epochs : numpy.ndarray
        Measurement time in TT J2000 ns of each measurement (n,).
    species : Species
        Ion species.
    inertial_to_swapi : numpy.ndarray
        Rotation matrix from an inertial frame to the SWAPI frame of each measurement
        (n, 3, 3).
    calibration : SwapiResponseCalibration
        Instrument calibration data.

    Returns
    -------
    MaxwellianModel
        The forward model.

    Raises
    ------
    ValueError
        If any ESA voltage is non-positive or non-finite.
    """
    esa_voltages = np.asarray(esa_voltages, dtype=float)
    invalid_voltages = ~(np.isfinite(esa_voltages) & (esa_voltages > 0))
    if invalid_voltages.any():
        raise ValueError(
            "ESA voltage magnitudes must be positive and finite, got "
            f"{esa_voltages[invalid_voltages]}."
        )
    epochs = np.asarray(epochs, dtype=np.int64)
    # C-ordered float64 for performance and stability reasons
    rotations = np.array(inertial_to_swapi, dtype=float, order="C")
    speeds = passband_center_speed(esa_voltages, species)
    areas = calibration.central_effective_area_table.evaluate(
        esa_voltages, epochs, species
    )
    passband_fit_table = calibration.passband_fit_table
    responses = NumbaList(
        [
            MeasurementSpeciesResponse(
                esa_voltage=float(esa_voltages[i]),
                epoch=int(epochs[i]),
                mass_kg=float(species.mass_kg),
                charge_c=float(species.charge_c),
                central_speed=float(speeds[i]),
                adjusted_central_effective_area=float(areas[i]),
                sg_passband=passband_fit_table.evaluate_passband(esa_voltages[i], "SG"),
                oa_passband=passband_fit_table.evaluate_passband(esa_voltages[i], "OA"),
                azimuthal_transmission=calibration.azimuthal_transmission,
                inertial_to_swapi=rotations[i],
            )
            for i in range(esa_voltages.size)
        ]
    )

    # intentionally a plain Python closure to avoid recompilation
    def model(
        density: float, temperature: float, velocity_inertial_sc: npt.ArrayLike
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Compute the ideal count rates and their Jacobian.

        Parameters
        ----------
        density : float
            Number density in cm^-3.
        temperature : float
            Temperature in K.
        velocity_inertial_sc : numpy.ndarray
            Bulk flow velocity relative to the spacecraft in the inertial frame in
            km/s (3,).

        Returns
        -------
        rates : numpy.ndarray
            Ideal (pre-deadtime) coincidence rates in counts/s (n,).
        jacobian : numpy.ndarray
            Derivatives of ``rates`` (n, 5) w.r.t. ln(density), ln(temperature)
            and the components of velocity_inertial_sc.
        """
        # normalize types to avoid recompiling
        return _maxwellian_count_rates(
            float(density),
            float(temperature),
            np.ascontiguousarray(velocity_inertial_sc, dtype=float),
            responses,
        )

    return model


@numba.njit
def _maxwellian_count_rates(
    density: float,
    temperature: float,
    velocity_inertial_sc: npt.NDArray[np.float64],
    responses: NumbaList[MeasurementSpeciesResponse],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the ideal count rates of a Maxwellian and their Jacobian.

    Parameters
    ----------
    density : float
        Number density in cm^-3.
    temperature : float
        Temperature in K.
    velocity_inertial_sc : numpy.ndarray
        Bulk flow velocity relative to the spacecraft in the inertial frame in
        km/s (3,).
    responses : numba.typed.List[MeasurementSpeciesResponse]
        Instrument response of each measurement (n,).

    Returns
    -------
    rates : numpy.ndarray
        Ideal (pre-deadtime) coincidence rates in counts/s (n,).
    jacobian : numpy.ndarray
        Derivatives of ``rates`` (n, 5) w.r.t. ln(density), ln(temperature)
        and the components of velocity_inertial_sc.
    """
    n = len(responses)
    rates = np.empty(n)
    jacobian = np.empty((n, 5))
    for i in range(n):
        response = responses[i]
        velocity_xyz = response.inertial_to_swapi @ velocity_inertial_sc
        rates[i], jacobian_row = calculate_integral(
            density, temperature, velocity_xyz, response
        )
        jacobian[i, :2] = jacobian_row[:2]
        # dv_swapi/dv_inertial = inertial_to_swapi, and
        # dr/dv_inertial = dr/dv_swapi * dv_swapi/dv_inertial
        jacobian[i, 2:] = jacobian_row[2:] @ response.inertial_to_swapi
    return rates, jacobian
