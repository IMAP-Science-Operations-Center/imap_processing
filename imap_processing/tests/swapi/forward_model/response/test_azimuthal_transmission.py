import numpy as np
import pandas as pd
import pytest

from imap_processing.swapi.forward_model.response.azimuthal_transmission import (
    AzimuthalTransmissionTable,
    interpolate_azimuthal_transmission,
)

pytestmark = pytest.mark.external_test_data


def test_interpolate_azimuthal_transmission_matches_expected(swapi_test_data_path):
    path = (
        swapi_test_data_path / "lut/imap_swapi_azimuthal-transmission_20250924_v001.csv"
    )
    target_azimuths = np.linspace(-720, 720)
    df = pd.read_csv(path).fillna(0)
    instance = AzimuthalTransmissionTable.from_csv(path)
    actual = np.stack(
        [interpolate_azimuthal_transmission(instance, x) for x in target_azimuths]
    )
    expected = np.interp(
        x=np.abs((target_azimuths + 180) % 360 - 180),
        xp=df.abs_azimuth.values,
        fp=df.transmission.values,
    )
    assert actual == pytest.approx(expected)
