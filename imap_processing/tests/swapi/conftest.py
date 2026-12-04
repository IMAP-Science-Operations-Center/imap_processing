import pytest

from imap_processing.swapi.forward_model.response.calibration import (
    SwapiResponseCalibration,
)


@pytest.fixture(scope="session")
def swapi_test_data_path(imap_tests_path):
    return imap_tests_path / "swapi/"


@pytest.fixture(scope="session")
def swapi_l0_test_data_path(swapi_test_data_path):
    return swapi_test_data_path / "l0_data/"


@pytest.fixture(scope="session")
def swapi_l0_validation_data_path(swapi_test_data_path):
    return swapi_test_data_path / "l0_validation_data/"


@pytest.fixture(scope="session")
def swapi_calibration(
    swapi_test_data_path, _download_test_data
) -> SwapiResponseCalibration:
    lut_path = swapi_test_data_path / "lut"
    return SwapiResponseCalibration.from_files(
        passband_fit_coefficients_path=lut_path
        / "imap_swapi_passband-fit-coefficients_20250924_v001.csv",
        central_effective_area_path=lut_path
        / "imap_swapi_central-effective-area_20250924_v001.csv",
        efficiency_path=lut_path / "imap_swapi_efficiency-lut_20241020_v002.dat",
        azimuthal_transmission_path=lut_path
        / "imap_swapi_azimuthal-transmission_20250924_v001.csv",
    )
