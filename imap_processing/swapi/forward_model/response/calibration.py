"""The calibration tables used for the SWAPI forward model."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from imap_processing.swapi.forward_model.response.azimuthal_transmission import (
    AzimuthalTransmissionTable,
)
from imap_processing.swapi.forward_model.response.central_effective_area import (
    CentralEffectiveAreaTable,
)
from imap_processing.swapi.forward_model.response.passband_fit import PassbandFitTable


@dataclass(frozen=True)
class SwapiResponseCalibration:
    """
    A bundle of SWAPI calibration data needed by the forward model.

    Attributes
    ----------
    passband_fit_table : PassbandFitTable
        Passband calibration data.
    central_effective_area_table : CentralEffectiveAreaTable
        Central effective area calibration data.
    azimuthal_transmission : AzimuthalTransmissionTable
        Azimuthal transmission calibration data.
    """

    passband_fit_table: PassbandFitTable
    central_effective_area_table: CentralEffectiveAreaTable
    azimuthal_transmission: AzimuthalTransmissionTable

    @classmethod
    def from_files(
        cls,
        *,
        passband_fit_coefficients_path: Path,
        central_effective_area_path: Path,
        efficiency_path: Path,
        azimuthal_transmission_path: Path,
    ) -> SwapiResponseCalibration:
        """
        Parse the ancillary files.

        Parameters
        ----------
        passband_fit_coefficients_path : pathlib.Path
            The ``passband-fit-coefficients`` ancillary file path.
        central_effective_area_path : pathlib.Path
            The ``central-effective-area`` ancillary file path.
        efficiency_path : pathlib.Path
            The ``efficiency-lut`` ancillary file path.
        azimuthal_transmission_path : pathlib.Path
            The ``azimuthal-transmission`` ancillary file path.

        Returns
        -------
        SwapiResponseCalibration
            The calibration data.
        """
        return cls(
            passband_fit_table=PassbandFitTable.from_csv(
                path=passband_fit_coefficients_path
            ),
            central_effective_area_table=CentralEffectiveAreaTable.from_files(
                central_effective_area_path=central_effective_area_path,
                efficiency_path=efficiency_path,
            ),
            azimuthal_transmission=AzimuthalTransmissionTable.from_csv(
                path=azimuthal_transmission_path
            ),
        )
