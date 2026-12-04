from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy import differentiate
from scipy.spatial.transform import Rotation

from imap_processing.spice.time import et_to_ttj2000ns, str_to_et
from imap_processing.swapi.constants import Species
from imap_processing.swapi.forward_model.look_angles import (
    spherical_look_to_cartesian_flow,
)
from imap_processing.swapi.forward_model.maxwellian.builder import (
    maxwellian_model,
)
from imap_processing.swapi.forward_model.response.deadtime import deadtime_factor

pytestmark = pytest.mark.external_test_data

REFERENCE_RATES = pd.read_csv(
    Path(__file__).parent / "reference" / "maxwellian-reference-rates.csv"
).set_index(["density", "temperature", "bulk_speed", "bulk_azimuth", "bulk_elevation"])


@pytest.mark.parametrize(
    ("density", "temperature", "bulk_speed", "bulk_azimuth", "bulk_elevation"),
    REFERENCE_RATES.index,
    ids=[
        f"n{n:g}_T{t:.0f}_v{v:g}_az{az:g}_el{el:g}"
        for n, t, v, az, el in REFERENCE_RATES.index
    ],
)
def test_maxwellian_model_matches_reference(
    swapi_calibration,
    density,
    temperature,
    bulk_speed,
    bulk_azimuth,
    bulk_elevation,
):
    esa_voltages = REFERENCE_RATES.columns.astype(float).to_numpy()
    epoch = int(et_to_ttj2000ns(str_to_et("2026-01-01T00:00:00")))
    measurement_times = np.full(esa_voltages.size, epoch)
    # TODO (#3718) use non-constant rotation matrices or add a separate test for that
    inertial_to_swapi = np.broadcast_to(np.eye(3), (esa_voltages.size, 3, 3))
    model = maxwellian_model(
        esa_voltages=esa_voltages,
        epochs=measurement_times,
        species=Species.PROTON,
        inertial_to_swapi=inertial_to_swapi,
        calibration=swapi_calibration,
    )
    velocity_xyz = spherical_look_to_cartesian_flow(
        speed=bulk_speed, azimuth=bulk_azimuth, elevation=bulk_elevation
    )
    ideal_rates, _ = model(
        density=density, temperature=temperature, velocity_inertial_sc=velocity_xyz
    )
    observable_rates = ideal_rates * deadtime_factor(true_rate=ideal_rates)

    reference_rates = REFERENCE_RATES.loc[
        (density, temperature, bulk_speed, bulk_azimuth, bulk_elevation)
    ].to_numpy()

    rtol, atol = 0.01, 1e-4 * reference_rates.max()
    np.testing.assert_allclose(
        actual=observable_rates,
        desired=reference_rates,
        rtol=rtol,
        atol=atol,
        err_msg=(
            f"density={density} cm^-3, temperature={temperature} K, "
            f"bulk_speed={bulk_speed} km/s, bulk_azimuth={bulk_azimuth} deg, "
            f"bulk_elevation={bulk_elevation} deg\n"
        ),
    )


# TODO (#3718) review/rewrite tests below


@pytest.mark.parametrize(
    "inertial_to_swapi",
    [
        np.eye(3),
        Rotation.from_euler("zyx", [7.0, -3.0, 2.0], degrees=True).as_matrix(),
    ],
    ids=["identity", "rotated"],
)
@pytest.mark.parametrize(
    ("density", "temperature", "bulk_speed", "bulk_azimuth", "bulk_elevation"),
    REFERENCE_RATES.index,
    ids=[
        f"n{n:g}_T{t:.0f}_v{v:g}_az{az:g}_el{el:g}"
        for n, t, v, az, el in REFERENCE_RATES.index
    ],
)
def test_maxwellian_model_jacobian_matches_finite_differences(
    swapi_calibration,
    inertial_to_swapi,
    density,
    temperature,
    bulk_speed,
    bulk_azimuth,
    bulk_elevation,
):
    esa_voltages = REFERENCE_RATES.columns.astype(float).to_numpy()
    epoch = int(et_to_ttj2000ns(str_to_et("2026-01-01T00:00:00")))
    model = maxwellian_model(
        esa_voltages=esa_voltages,
        epochs=np.full(esa_voltages.size, epoch),
        species=Species.PROTON,
        inertial_to_swapi=np.broadcast_to(inertial_to_swapi, (esa_voltages.size, 3, 3)),
        calibration=swapi_calibration,
    )
    velocity_xyz = spherical_look_to_cartesian_flow(
        speed=bulk_speed, azimuth=bulk_azimuth, elevation=bulk_elevation
    )
    # parameters in the Jacobian's coordinates:
    # ln(density), ln(temperature), vx, vy, vz
    params = np.array([np.log(density), np.log(temperature), *velocity_xyz])
    _, jacobian = model(
        density=density, temperature=temperature, velocity_inertial_sc=velocity_xyz
    )

    def rates(p):
        flat = p.reshape(p.shape[0], -1).T
        out = [model(np.exp(q[0]), np.exp(q[1]), q[2:])[0] for q in flat]
        return np.moveaxis(np.reshape(out, (*p.shape[1:], -1)), -1, 0)

    velocity_scale = max(bulk_speed, 100.0)
    finite_differences = differentiate.jacobian(
        rates,
        params,
        order=2,
        maxiter=1,
        initial_step=1e-4 * np.array([1, 1, *[velocity_scale] * 3]),
    ).df

    scale = np.abs(finite_differences).max(axis=0)
    scale[2:] = scale[2:].max()
    assert np.all(scale > 0)
    np.testing.assert_allclose(
        actual=jacobian / scale,
        desired=finite_differences / scale,
        rtol=0,
        atol=0.1,
    )


@pytest.fixture
def reference_model(swapi_calibration):
    """Model for the reference's voltages."""
    esa_voltages = REFERENCE_RATES.columns.astype(float).to_numpy()
    epoch = int(et_to_ttj2000ns(str_to_et("2026-01-01T00:00:00")))
    return maxwellian_model(
        esa_voltages=esa_voltages,
        epochs=np.full(esa_voltages.size, epoch),
        species=Species.PROTON,
        inertial_to_swapi=np.broadcast_to(np.eye(3), (esa_voltages.size, 3, 3)),
        calibration=swapi_calibration,
    )


def test_maxwellian_model_zero_density_has_zero_rates(reference_model):
    rates, jacobian = reference_model(
        density=0.0, temperature=1e5, velocity_inertial_sc=[0.0, -450.0, 0.0]
    )
    np.testing.assert_array_equal(actual=rates, desired=0.0)
    np.testing.assert_array_equal(actual=jacobian, desired=0.0)


@pytest.mark.parametrize(
    "azimuth",
    [
        0.0,  # straight through sunglasses
        30.0,  # coming through open aperture
    ],
    ids=["sunglasses", "open_aperture"],
)
def test_maxwellian_model_zero_temperature_is_cold_beam(reference_model, azimuth):
    velocity = spherical_look_to_cartesian_flow(
        speed=450.0, azimuth=azimuth, elevation=0.0
    )
    rates, jacobian = reference_model(
        density=5.0, temperature=0.0, velocity_inertial_sc=velocity
    )
    assert np.isfinite(rates).all()
    assert np.isfinite(jacobian).all()
    assert rates.max() > 0
    # no temperature dependence at exactly zero temperature
    np.testing.assert_array_equal(actual=jacobian[:, 1], desired=0.0)


@pytest.mark.parametrize("temperature", [1e-20, 1e-6, 1e-3])
def test_maxwellian_model_cold_rates_match_zero_temperature(
    reference_model, temperature
):
    velocity = [0.0, -450.0, 0.0]
    cold_rates, _ = reference_model(
        density=5.0, temperature=0.0, velocity_inertial_sc=velocity
    )
    rates, jacobian = reference_model(
        density=5.0, temperature=temperature, velocity_inertial_sc=velocity
    )
    np.testing.assert_allclose(
        actual=rates, desired=cold_rates, rtol=0, atol=1e-3 * cold_rates.max()
    )
    # the derivative is zero for such cold temperatures
    assert jacobian[:, 1] == pytest.approx(0)


@pytest.mark.parametrize(
    ("density", "temperature", "velocity"),
    [
        (-1.0, 1e5, [0.0, -450.0, 0.0]),
        (1.0, -1.0, [0.0, -450.0, 0.0]),
        (np.nan, 1e5, [0.0, -450.0, 0.0]),
        (1.0, np.nan, [0.0, -450.0, 0.0]),
        (1.0, 1e5, [0.0, np.nan, 0.0]),
    ],
)
def test_maxwellian_model_invalid_inputs_are_nan(
    reference_model, density, temperature, velocity
):
    rates, jacobian = reference_model(
        density=density, temperature=temperature, velocity_inertial_sc=velocity
    )
    assert np.isnan(rates).all()
    assert np.isnan(jacobian).all()


@pytest.mark.parametrize("bad_voltage", [0.0, -100.0, np.nan, np.inf])
def test_maxwellian_model_rejects_invalid_voltages(swapi_calibration, bad_voltage):
    esa_voltages = np.array([1000.0, bad_voltage])
    epoch = int(et_to_ttj2000ns(str_to_et("2026-01-01T00:00:00")))
    with pytest.raises(
        ValueError, match="ESA voltage magnitudes must be positive and finite"
    ):
        maxwellian_model(
            esa_voltages=esa_voltages,
            epochs=np.full(esa_voltages.size, epoch),
            species=Species.PROTON,
            inertial_to_swapi=np.broadcast_to(np.eye(3), (esa_voltages.size, 3, 3)),
            calibration=swapi_calibration,
        )
