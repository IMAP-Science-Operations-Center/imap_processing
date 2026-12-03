import numpy as np

from imap_processing.swapi.fitting.dual_maxwellian import (
    DUAL_MAX_DENSITY_RATIO,
    DUAL_MAX_TEMPERATURE_RATIO,
    DUAL_MIN_DENSITY_RATIO,
    DUAL_MIN_TEMPERATURE_RATIO,
    _score_temperature_pairs,
)
from imap_processing.swapi.forward_model.response.deadtime import (
    SWAPI_DEADTIME_S,
    deadtime_factor,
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
