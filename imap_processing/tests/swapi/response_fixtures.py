"""SWAPI instrument response fixtures."""

import pytest

from imap_processing.swapi.forward_model.response.calibration import (
    SwapiResponseCalibration,
)


@pytest.fixture(scope="session")
def swapi_calibration(imap_tests_path) -> SwapiResponseCalibration:
    lut_path = imap_tests_path / "swapi/lut"
    return SwapiResponseCalibration.from_files(
        passband_fit_coefficients_path=lut_path / "passband-fit-coefficients.csv",
        central_effective_area_path=lut_path / "central-effective-area.csv",
        efficiency_path=lut_path / "efficiency-lut.dat",
        azimuthal_transmission_path=lut_path / "azimuthal-transmission.csv",
    )
