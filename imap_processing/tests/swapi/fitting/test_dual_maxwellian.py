import numpy as np
import pytest

from imap_processing.swapi.constants import Species
from imap_processing.swapi.fitting import dual_maxwellian
from imap_processing.swapi.fitting.common import OneMinuteChunk
from imap_processing.swapi.fitting.dual_maxwellian import (
    DUAL_MAX_DENSITY_RATIO,
    DUAL_MAX_TEMPERATURE_RATIO,
    DUAL_MIN_DENSITY_RATIO,
    DUAL_MIN_TEMPERATURE_RATIO,
    _score_temperature_pairs,
    fit_dual_maxwellian_no_spin,
)
from imap_processing.swapi.forward_model.maxwellian.builder import maxwellian_model
from imap_processing.swapi.forward_model.response.deadtime import (
    SWAPI_DEADTIME_S,
    deadtime_factor,
)
from imap_processing.tests.swapi.fitting.test_single_maxwellian import (
    _synthetic_chunk as _single_synthetic_chunk,
)


def test_score_temperature_pairs():
    temperatures = np.geomspace(0.01, 10.0, 16)
    steps = np.linspace(-3, 3, 62)
    unit_rates = 1e5 * np.exp(-(steps**2) / temperatures[:, None])
    ideal = 3.0 * unit_rates[4] + 0.5 * unit_rates[8]
    noise = np.random.default_rng(0).normal(1, 0.02, steps.size)
    count_rates = ideal * deadtime_factor(ideal) * noise

    core_densities, supra_densities, rmse = _score_temperature_pairs(
        unit_rates, count_rates, temperatures
    )
    densities = np.stack([core_densities, supra_densities], axis=-1)

    target = count_rates / (1 - SWAPI_DEADTIME_S * count_rates)
    expected_densities = np.zeros_like(densities)
    expected_rmse = np.full_like(rmse, np.inf)
    n_allowed = 0
    for i, j in np.ndindex(rmse.shape):
        if (
            not DUAL_MIN_TEMPERATURE_RATIO
            <= temperatures[j] / temperatures[i]
            <= DUAL_MAX_TEMPERATURE_RATIO
        ):
            continue
        n_allowed += 1
        design = np.column_stack([unit_rates[i], unit_rates[j]])
        pair_densities = np.linalg.lstsq(design, target, rcond=None)[0]
        core, supra = pair_densities
        if (
            core >= 0
            and supra >= 0
            and supra <= DUAL_MAX_DENSITY_RATIO * core
            and supra >= DUAL_MIN_DENSITY_RATIO * core
        ):
            expected_densities[i, j] = pair_densities
            residual = design @ pair_densities - target
            expected_rmse[i, j] = np.sqrt(np.mean(residual**2))

    assert 0 < np.isfinite(expected_rmse).sum() < n_allowed
    np.testing.assert_allclose(densities, expected_densities, rtol=1e-6)
    np.testing.assert_allclose(rmse, expected_rmse, rtol=1e-6)


@pytest.mark.external_test_data
def test_fit_dual_maxwellian_no_spin(swapi_calibration):
    chunk = _synthetic_chunk(
        swapi_calibration,
        velocity=[0.0, -400.0, 0.0],
        populations=[(5.0, 80_000.0), (0.25, 800_000.0)],
    )

    fit = fit_dual_maxwellian_no_spin(chunk, calibration=swapi_calibration)

    assert fit.speed == pytest.approx(400.0, rel=0.01)
    assert fit.core_density == pytest.approx(5.0, rel=0.05)
    assert fit.core_temperature == pytest.approx(80_000.0, rel=0.05)
    assert fit.suprathermal_density == pytest.approx(0.25, rel=0.05)
    assert fit.suprathermal_temperature == pytest.approx(800_000.0, rel=0.05)
    assert fit.r_squared == pytest.approx(1.0, abs=1e-6)


@pytest.mark.external_test_data
@pytest.mark.parametrize(
    "populations",
    [
        pytest.param([(0.0, 80_000.0)], id="no_counts"),
        pytest.param([(5.0, 80_000.0)], id="single_population"),
    ],
)
def test_fit_dual_maxwellian_no_spin_returns_none(swapi_calibration, populations):
    chunk = _synthetic_chunk(
        swapi_calibration, velocity=[0.0, -400.0, 0.0], populations=populations
    )

    assert fit_dual_maxwellian_no_spin(chunk, calibration=swapi_calibration) is None


@pytest.mark.external_test_data
def test_fit_dual_maxwellian_no_spin_not_converged(swapi_calibration, monkeypatch):
    chunk = _synthetic_chunk(
        swapi_calibration,
        velocity=[0.0, -400.0, 0.0],
        populations=[(5.0, 80_000.0), (0.25, 800_000.0)],
    )
    # sone evaluation is not enough to converge, so least_squares hits max_nfev
    monkeypatch.setattr(dual_maxwellian, "MAX_FIT_EVALUATIONS", 1)

    assert fit_dual_maxwellian_no_spin(chunk, calibration=swapi_calibration) is None


def _synthetic_chunk(swapi_calibration, *, velocity, populations):
    """Build a chunk from the sum of (density, temperature) proton Maxwellians."""
    chunk = _single_synthetic_chunk(
        swapi_calibration, velocity=velocity, density=1.0, temperature=1.0
    )
    chunk_model = maxwellian_model(
        esa_voltages=chunk.esa_voltages.ravel(),
        epochs=chunk.epochs.ravel(),
        inertial_to_swapi=chunk.inertial_to_swapi.reshape(-1, 3, 3),
        species=Species.PROTON,
        calibration=swapi_calibration,
    )
    ideal = sum(
        chunk_model(density, temperature, np.asarray(velocity))[0]
        for density, temperature in populations
    ).reshape(chunk.epochs.shape)
    return OneMinuteChunk(
        count_rates=ideal * deadtime_factor(ideal),
        esa_voltages=chunk.esa_voltages,
        epochs=chunk.epochs,
        inertial_to_swapi=chunk.inertial_to_swapi,
    )
