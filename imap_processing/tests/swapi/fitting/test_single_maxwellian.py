import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from imap_processing.swapi.constants import (
    NOMINAL_K_FACTOR,
    SWEEP_CADENCE_SECONDS,
    Species,
)
from imap_processing.swapi.fitting import single_maxwellian
from imap_processing.swapi.fitting.common import OneMinuteChunk
from imap_processing.swapi.fitting.single_maxwellian import (
    fit_single_maxwellian_no_spin,
    fit_single_maxwellian_with_spin,
)
from imap_processing.swapi.forward_model.maxwellian.builder import maxwellian_model
from imap_processing.swapi.forward_model.response.deadtime import deadtime_factor
from imap_processing.swapi.forward_model.response.measurement_times import (
    sweep_measurement_times,
)

pytestmark = pytest.mark.external_test_data


def test_fit_single_maxwellian_no_spin(swapi_calibration):
    velocity = [0.0, -400.0, 0.0]
    chunk = _synthetic_chunk(
        swapi_calibration, velocity=velocity, density=5.0, temperature=80_000.0
    )

    fit = fit_single_maxwellian_no_spin(chunk, calibration=swapi_calibration)

    assert fit.speed == pytest.approx(400.0, rel=0.01)
    assert fit.density == pytest.approx(5.0, rel=0.05)
    assert fit.temperature == pytest.approx(80_000.0, rel=0.05)


def test_fit_single_maxwellian_with_spin(swapi_calibration):
    velocity = [15.0, -450.0, -15.0]
    chunk = _synthetic_chunk(
        swapi_calibration, velocity=velocity, density=5.0, temperature=100_000.0
    )
    seed = fit_single_maxwellian_no_spin(chunk, calibration=swapi_calibration)

    fit = fit_single_maxwellian_with_spin(
        chunk, calibration=swapi_calibration, seed=seed
    )

    assert np.linalg.norm(fit.velocity) == pytest.approx(
        np.linalg.norm(velocity), rel=0.01
    )
    np.testing.assert_allclose(fit.velocity, velocity, atol=5.0)
    assert fit.density == pytest.approx(5.0, rel=0.05)
    assert fit.temperature == pytest.approx(100_000.0, rel=0.05)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-6)


def test_fit_single_maxwellian_no_spin_not_converged(swapi_calibration, monkeypatch):
    chunk = _synthetic_chunk(
        swapi_calibration,
        velocity=[0.0, -400.0, 0.0],
        density=5.0,
        temperature=80_000.0,
    )
    # one evaluation is not enough to converge, so least_squares hits max_nfev
    monkeypatch.setattr(single_maxwellian, "MAX_FIT_EVALUATIONS", 1)

    assert fit_single_maxwellian_no_spin(chunk, calibration=swapi_calibration) is None


def test_fit_single_maxwellian_with_spin_not_converged(swapi_calibration, monkeypatch):
    chunk = _synthetic_chunk(
        swapi_calibration,
        velocity=[15.0, -450.0, -15.0],
        density=5.0,
        temperature=100_000.0,
    )
    seed = fit_single_maxwellian_no_spin(chunk, calibration=swapi_calibration)
    # one evaluation is not enough to converge, so least_squares hits max_nfev
    monkeypatch.setattr(single_maxwellian, "MAX_FIT_EVALUATIONS", 1)

    fit = fit_single_maxwellian_with_spin(
        chunk, calibration=swapi_calibration, seed=seed
    )

    assert fit is None


def _synthetic_chunk(swapi_calibration, *, velocity, density, temperature):
    epoch = 820_000_000_000_000_000
    cadence_ns = int(SWEEP_CADENCE_SECONDS * 1e9)
    esa_voltages = np.geomspace(100, 20_000, 62)[::-1] / NOMINAL_K_FACTOR
    chunk_voltages = np.tile(esa_voltages, (5, 1))
    sweep_start_epochs = [epoch + i * cadence_ns for i in range(5)]
    epochs = np.array(
        [sweep_measurement_times(start)[1:63] for start in sweep_start_epochs]
    )
    spin_phase_degrees = 360 * ((epochs - sweep_start_epochs[0]) / 1e9) / 14.889
    inertial_to_swapi = (
        Rotation.from_euler("y", -spin_phase_degrees.reshape(-1, 1), degrees=True)
        .as_matrix()
        .reshape(*epochs.shape, 3, 3)
    )
    chunk_model = maxwellian_model(
        esa_voltages=chunk_voltages.ravel(),
        epochs=epochs.ravel(),
        inertial_to_swapi=inertial_to_swapi.reshape(-1, 3, 3),
        species=Species.PROTON,
        calibration=swapi_calibration,
    )
    ideal = chunk_model(density, temperature, np.asarray(velocity))[0].reshape(
        epochs.shape
    )
    observable = ideal * deadtime_factor(ideal)
    return OneMinuteChunk(
        count_rates=observable,
        esa_voltages=chunk_voltages,
        epochs=epochs,
        inertial_to_swapi=inertial_to_swapi,
    )
