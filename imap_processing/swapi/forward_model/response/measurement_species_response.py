"""Response function information per measurement and species."""

from __future__ import annotations

from typing import NamedTuple, TypeVar, cast

import numpy as np
import numpy.typing as npt

from imap_processing.swapi.constants import (
    METERS_PER_KILOMETER,
    PROTON_CHARGE_C,
    PROTON_MASS_KG,
    SIMION_K_FACTOR,
    Species,
)
from imap_processing.swapi.forward_model.response.azimuthal_transmission import (
    AzimuthalTransmissionTable,
)
from imap_processing.swapi.forward_model.response.passband import PassbandGrid


class MeasurementSpeciesResponse(NamedTuple):
    """
    Response function information for a particular measurement and species.

    A measurement refers to a particular coincidence rate for a specific sweep and ESA
    step, associated with a particular measurement time.

    Attributes
    ----------
    esa_voltage : float
        ESA voltage magnitude of the measurement in V.
    epoch : int
        Measurement time in TT J2000 ns.
    mass_kg : float
        Species mass in kg.
    charge_c : float
        Species charge in C.
    central_speed : float
        Speed at the center of the passband in km/s.
    adjusted_central_effective_area : float
        Effective area at 0 elevation for the measurement's ESA voltage,
        accounting for time-variable relative efficiency.
    sg_passband : Passband
        Sunglasses passband for the measurement's ESA voltage.
    oa_passband : Passband
        Open aperture passband for the measurement's ESA voltage.
    azimuthal_transmission : AzimuthalTransmissionTable
        Azimuthal transmission table (included for convenience; independent of ESA
        voltage).
    inertial_to_swapi : numpy.ndarray
        Rotation matrix (3, 3) from an inertial frame to SWAPI coordinates,
        accounting for the measurement time.
    """

    esa_voltage: float
    epoch: int
    mass_kg: float
    charge_c: float
    central_speed: float
    adjusted_central_effective_area: float
    sg_passband: PassbandGrid
    oa_passband: PassbandGrid
    azimuthal_transmission: AzimuthalTransmissionTable
    inertial_to_swapi: npt.NDArray[np.float64]


# this would not be necessary in Python 3.12+
VoltageT = TypeVar("VoltageT", float, npt.NDArray[np.float64])


def passband_center_speed(esa_voltages: VoltageT, species: Species) -> VoltageT:
    """
    Compute the passband-center speed as a function of ESA voltage.

    The central speed is ``v_0^s = sqrt(2 k* q^s |V| / m^s)``, where
    ``k* = SIMION_K_FACTOR`` is the peak ``(E/q)/|V|`` at 0 elevation from
    high-resolution SIMION simulations.

    The function is automatically vectorized for non-scalar input.

    Parameters
    ----------
    esa_voltages : float or numpy.ndarray
        ESA voltage magnitude(s) in V.
    species : Species
        Ion species.

    Returns
    -------
    float or numpy.ndarray
        Central speed(s) in km/s.
    """
    speeds = (
        np.sqrt(
            2.0
            * SIMION_K_FACTOR
            * np.asarray(esa_voltages, dtype=float)
            * (PROTON_CHARGE_C / PROTON_MASS_KG)
            / species.mass_per_charge
        )
        / METERS_PER_KILOMETER
    )
    return cast(VoltageT, speeds)
