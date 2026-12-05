"""Fit a core plus suprathermal proton Maxwellian to SWAPI count rates."""

from __future__ import annotations

from functools import partial
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
from scipy.constants import Boltzmann, proton_mass
from scipy.interpolate import interp1d
from scipy.optimize import curve_fit

from imap_processing.swapi.constants import Species
from imap_processing.swapi.fitting.common import (
    MAX_FIT_EVALUATIONS,
    MIN_INITIAL_DENSITY,
    OneMinuteChunk,
    boresight_aligned_ideal_rates_and_jacobian,
    least_squares_with_jacobian,
    peak_window,
    proton_model,
    r_squared,
)
from imap_processing.swapi.forward_model.maxwellian.builder import MaxwellianModel
from imap_processing.swapi.forward_model.response.calibration import (
    SwapiResponseCalibration,
)
from imap_processing.swapi.forward_model.response.deadtime import (
    correct_deadtime,
    simulate_deadtime,
    simulate_deadtime_with_jacobian,
)
from imap_processing.swapi.forward_model.response.measurement_species_response import (
    passband_center_speed,
)

# grid of temperature normalized to the bulk energy: kT / (m v^2 / 2)
# the lower end is lower than the instrument's energy resolution for a given bulk energy
# the upper end corresponds to roughly 10^8 K.
DUAL_GRID_MIN_NORMALIZED_TEMPERATURE = 1e-4
DUAL_GRID_MAX_NORMALIZED_TEMPERATURE = 10.0
DUAL_GRID_NUM_INTERPOLATED_TEMPERATURES = 128
# number to compute exactly; the rest are interpolated.
DUAL_GRID_NUM_EVALUATED_TEMPERATURES = 16
DUAL_GRID_MINIMUM_RATE = 0.1

DUAL_GRID_SPEED_FACTORS: npt.NDArray[np.float64] = np.geomspace(0.5, 2, 71)
DUAL_MIN_TEMPERATURE_RATIO = 2
DUAL_MAX_TEMPERATURE_RATIO = 20.0
DUAL_MAX_DENSITY_RATIO = 0.5
DUAL_MIN_DENSITY_RATIO = 1e-3
# order of the fit parameters (although they are logarithmic in the fit)
DUAL_STATE_KEYS = ("Nc", "Tc", "V", "Ns_Nc", "Ts_Tc")


class DualNoSpinMaxwellianFit(NamedTuple):
    """
    Result of ``fit_dual_maxwellian_no_spin``.

    Attributes
    ----------
    core_density : float
        Core proton density in cm^-3.
    core_temperature : float
        Core proton temperature in K.
    suprathermal_density : float
        Suprathermal proton density in cm^-3.
    suprathermal_temperature : float
        Suprathermal proton temperature in K.
    speed : float
        Bulk speed along the spin axis, shared by both populations, in km/s.
    r_squared : float
        R^2 of the sweep-mean rates in the peak window.
    """

    core_density: float
    core_temperature: float
    suprathermal_density: float
    suprathermal_temperature: float
    speed: float
    r_squared: float


def fit_dual_maxwellian_no_spin(
    chunk: OneMinuteChunk,
    *,
    calibration: SwapiResponseCalibration,
) -> DualNoSpinMaxwellianFit | None:
    """
    Fit the mean sweep with a core plus suprathermal proton Maxwellian.

    Parameters
    ----------
    chunk : OneMinuteChunk
        The measurements to fit.
    calibration : SwapiResponseCalibration
        Instrument calibration data.

    Returns
    -------
    result : DualNoSpinMaxwellianFit or None
        Fit result. None if the fit fails.
    """
    # window data
    sweep_mean_rates = chunk.count_rates.mean(axis=0)
    window = peak_window(chunk.count_rates)
    first_sweep_model = proton_model(chunk, calibration, nospin=True)

    # initial state through grid search
    initial_state = _dual_maxwellian_grid_search(
        first_sweep_model,
        sweep_mean_rates,
        central_speeds=passband_center_speed(chunk.esa_voltages[0], Species.PROTON),
    )
    if initial_state is None:
        return None

    # optimize
    x0 = [np.log(initial_state[key]) for key in DUAL_STATE_KEYS]

    fit = least_squares_with_jacobian(
        partial(
            _dual_residuals_and_jacobian,
            model=first_sweep_model,
            count_rates=sweep_mean_rates,
        ),
        x0=x0,
        method="lm",
        xtol=1e-4,
        x_scale=1.0,
        max_nfev=MAX_FIT_EVALUATIONS,
    )
    if not fit.success:
        return None

    with np.errstate(over="ignore", under="ignore"):
        fitted_values = {
            key: float(np.exp(value))
            for key, value in zip(DUAL_STATE_KEYS, fit.x, strict=True)
        }
    if not (
        all(np.isfinite(value) and value > 0 for value in fitted_values.values())
        and np.all(np.isfinite(fit.fun))
    ):
        return None

    density_ratio_in_range = (
        DUAL_MIN_DENSITY_RATIO <= fitted_values["Ns_Nc"] <= DUAL_MAX_DENSITY_RATIO
    )
    temperature_ratio_in_range = (
        DUAL_MIN_TEMPERATURE_RATIO
        <= fitted_values["Ts_Tc"]
        <= DUAL_MAX_TEMPERATURE_RATIO
    )
    if not density_ratio_in_range or not temperature_ratio_in_range:
        return None

    # goodness-of-fit computation
    model_rates = fit.fun + sweep_mean_rates
    # R^2 is only computed on the peak window even though all points are used to fit
    r2 = r_squared(model_rates[window], sweep_mean_rates[window])

    result = DualNoSpinMaxwellianFit(
        core_density=fitted_values["Nc"],
        core_temperature=fitted_values["Tc"],
        suprathermal_density=fitted_values["Ns_Nc"] * fitted_values["Nc"],
        suprathermal_temperature=fitted_values["Ts_Tc"] * fitted_values["Tc"],
        speed=fitted_values["V"],
        r_squared=r2,
    )
    return result


def _dual_maxwellian_grid_search(
    first_sweep_model: MaxwellianModel,
    sweep_mean_rates: npt.NDArray[np.float64],
    *,
    central_speeds: npt.NDArray[np.float64],
) -> dict[str, float] | None:
    """
    3D grid search for the speed, the core temperature, suprathermal temperature.

    For computational efficiency, the forward model is evaluated on a limited set of
    temperatures with the bulk speed set to the peak speed. It is then interpolated to a
    finer temperature grid. It is further interpolated in speed, which changes the
    temperature grid accordingly for each speed.

    Parameters
    ----------
    first_sweep_model : MaxwellianModel
        Forward model of the measurements in the first sweep.
    sweep_mean_rates : numpy.ndarray of float64, shape (n,)
        Coincidence count rates in counts per second, averaged over sweeps.
    central_speeds : numpy.ndarray of float64, shape (n,)
        Proton passband central speed of each ESA step in km/s.

    Returns
    -------
    initial_state : dict[str | float] or None
        The initial state dictionary.
    """
    peak_speed = float(central_speeds[np.argmax(sweep_mean_rates)])
    # K per (km/s)^2
    temperature_factor = 0.5 * proton_mass * 1e6 / Boltzmann
    # normalized temperatures to evaluate the forward model at
    evaluated_normalized_temperatures: npt.NDArray[np.float64] = np.geomspace(
        DUAL_GRID_MIN_NORMALIZED_TEMPERATURE,
        DUAL_GRID_MAX_NORMALIZED_TEMPERATURE,
        DUAL_GRID_NUM_EVALUATED_TEMPERATURES,
    )
    # evaluate the forward model at each normalized temperature for the peak speed
    evaluated_rates = [
        boresight_aligned_ideal_rates_and_jacobian(
            np.log([1.0, t * temperature_factor * peak_speed**2, peak_speed]),
            model=first_sweep_model,
        )[0]
        + DUAL_GRID_MINIMUM_RATE
        for t in evaluated_normalized_temperatures
    ]
    # interpolate linearly in ln(C) vs ln(kT/[peak energy])
    normalized_temperatures: npt.NDArray[np.float64] = np.geomspace(
        DUAL_GRID_MIN_NORMALIZED_TEMPERATURE,
        DUAL_GRID_MAX_NORMALIZED_TEMPERATURE,
        DUAL_GRID_NUM_INTERPOLATED_TEMPERATURES,
    )
    temperature_interpolator = interp1d(
        np.log(evaluated_normalized_temperatures), np.log(evaluated_rates), axis=0
    )
    temperature_interpolated_log_rates = temperature_interpolator(
        np.log(normalized_temperatures)
    )

    # linear interpolator in ln(C) vs ln(v / v_peak)
    # note that log_relative_speeds is important to keep since
    # speed_interpolator.x is sorted
    log_relative_speeds = np.log(central_speeds / peak_speed)
    speed_interpolator = interp1d(
        log_relative_speeds,
        temperature_interpolated_log_rates,
        axis=1,
        bounds_error=False,
        fill_value=np.log(DUAL_GRID_MINIMUM_RATE),
    )

    # best grid point so far as (rmse, speed factor, core index, supra index)
    best: tuple[float, float, int, int] | None = None
    for trial_factor in DUAL_GRID_SPEED_FACTORS:
        # for a given normalized temperature, the count rate at step i as a function of
        # bulk speed vb is given by ``C_i(vb) = C_vb(ln(v_i / vb))``.
        # The assumption is that the shape of C_vb(ln(v_i/vb)) is approximately
        # independent of ``vb``. (Any change in scale is inconsequential since the
        # density is refitted.) To scale ``vb`` from peak speed ``vp`` by ``f``:
        #    C_i(vb = f * vp) = C(ln(v_i / (f*vp))) = C(x_i - ln(f)),
        # where ``x_i = ln(v_i/vp)``.
        unit_rates = np.exp(
            speed_interpolator(log_relative_speeds - np.log(trial_factor))
        )

        # RMS residual of every temperature pair (infinite if rejected)
        _, _, rmse = _score_temperature_pairs(
            np.maximum(0, unit_rates - DUAL_GRID_MINIMUM_RATE),
            np.maximum(0, sweep_mean_rates - DUAL_GRID_MINIMUM_RATE),
            normalized_temperatures,
        )

        # index and rmse of optimal point
        trial_core, trial_supra = np.unravel_index(np.argmin(rmse), rmse.shape)
        min_rmse = float(rmse[trial_core, trial_supra])

        # update if better than current best solution
        if np.isfinite(min_rmse) and (best is None or min_rmse < best[0]):
            best = (min_rmse, float(trial_factor), int(trial_core), int(trial_supra))

    # skip if no valid grid search solution
    if best is None:
        return None

    _, best_factor, core_index, supra_index = best
    speed = peak_speed * best_factor

    core_temperature, supra_temperature = (
        float(normalized_temperatures[index] * temperature_factor * speed**2)
        for index in (core_index, supra_index)
    )

    # exact (not interpolated) count rate basis vectors at the optimal point
    # keyed by population, shape (esa step,)
    unit_rates = {
        population: boresight_aligned_ideal_rates_and_jacobian(
            np.log([1.0, temperature, speed]), model=first_sweep_model
        )[0]
        for population, temperature in (
            ("core", core_temperature),
            ("supra", supra_temperature),
        )
    }

    # refit the optimal pair's densities against the exact spectra.
    core_density, density_ratio = curve_fit(
        lambda x, nc, ns_over_nc: simulate_deadtime(
            nc * (x["core"] + ns_over_nc * x["supra"])
        ),
        xdata=unit_rates,
        ydata=sweep_mean_rates,
        p0=[
            # initial core density: 1 per cc
            1.0,
            # initial supra/core density ratio: center of the bounds
            0.5 * (DUAL_MIN_DENSITY_RATIO + DUAL_MAX_DENSITY_RATIO),
        ],
        bounds=(
            # min [core density, supra/core density ratio]
            [MIN_INITIAL_DENSITY, DUAL_MIN_DENSITY_RATIO],
            # max [core density, supra/core density ratio]
            [np.inf, DUAL_MAX_DENSITY_RATIO],
        ),
    )[0]

    # TODO better return type
    return {
        "Nc": float(core_density),
        "Tc": float(core_temperature),
        "V": float(speed),
        "Ns_Nc": float(density_ratio),
        "Ts_Tc": float(supra_temperature / core_temperature),
    }


def _score_temperature_pairs(
    unit_rates: npt.NDArray[np.float64],
    count_rates: npt.NDArray[np.float64],
    temperatures: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute best-fit densities and RMS residual of each temperature pair.

    Uses a custom optimized approach to optimizing.

    Parameters
    ----------
    unit_rates : numpy.ndarray of float64, shape (n_temperatures, n)
        Unit-density ideal rates at each grid temperature.
    count_rates : numpy.ndarray of float64, shape (n,)
        Coincidence count rates in counts per second.
    temperatures : numpy.ndarray of float64, shape (n_temperatures,)
        Grid temperatures of ``unit_rates``.

    Returns
    -------
    core_densities : numpy.ndarray of float64, shape (n_temperatures, n_temperatures)
        Core density in cm^-3, indexed by (core, suprathermal) grid index; zero
        for rejected pairs.
    supra_densities : numpy.ndarray of float64, shape (n_temperatures, n_temperatures)
        Suprathermal density in cm^-3, indexed by (core, suprathermal) grid
        index; zero for rejected pairs.
    rmse : numpy.ndarray of float64, shape (n_temperatures, n_temperatures)
        RMS residual in counts/s; infinite for pairs that are not scored.
    """
    ideal_rates = correct_deadtime(count_rates)
    gram = unit_rates @ unit_rates.T
    projections = unit_rates @ ideal_rates
    g, p = np.diag(gram), projections

    with np.errstate(divide="ignore", invalid="ignore"):
        determinant = g[:, None] * g[None, :] - gram**2
        n_core = (g[None, :] * p[:, None] - gram * p[None, :]) / determinant
        n_supra = (g[:, None] * p[None, :] - gram * p[:, None]) / determinant
        temperature_ratio = temperatures[None, :] / temperatures[:, None]
        valid = (
            (temperature_ratio >= DUAL_MIN_TEMPERATURE_RATIO)
            & (temperature_ratio <= DUAL_MAX_TEMPERATURE_RATIO)
            & (n_core >= 0)
            & (n_supra >= 0)
            & (n_supra <= DUAL_MAX_DENSITY_RATIO * n_core)
            & (n_supra >= DUAL_MIN_DENSITY_RATIO * n_core)
        )
        n_core = np.where(valid, n_core, 0)
        n_supra = np.where(valid, n_supra, 0)

    residual_sq = np.sum(ideal_rates**2) - n_core * p[:, None] - n_supra * p[None, :]
    rmse = np.sqrt(np.maximum(residual_sq, 0) / len(count_rates))
    return n_core, n_supra, np.where(valid & np.isfinite(rmse), rmse, np.inf)


def _dual_residuals_and_jacobian(
    x: npt.NDArray[np.float64],
    *,
    model: MaxwellianModel,
    count_rates: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the residuals of a core plus suprathermal along the spin axis.

    Parameters
    ----------
    x : numpy.ndarray
        Logs of the parameters named in ``DUAL_STATE_KEYS``, matching its order.
    model : MaxwellianModel
        Forward model of the measurements.
    count_rates : numpy.ndarray of float64, shape (n,)
        Coincidence count rates in counts per second.

    Returns
    -------
    residuals : numpy.ndarray
        Post-deadtime model minus observed rates in counts/s (n,).
    jacobian : numpy.ndarray
        Derivatives of ``residuals`` w.r.t. ``state`` (n, 5).
    """
    # TODO add a test for this using numerical derivative
    log_n_core = x[DUAL_STATE_KEYS.index("Nc")]
    log_t_core = x[DUAL_STATE_KEYS.index("Tc")]
    log_speed = x[DUAL_STATE_KEYS.index("V")]
    log_n_ratio = x[DUAL_STATE_KEYS.index("Ns_Nc")]
    log_t_ratio = x[DUAL_STATE_KEYS.index("Ts_Tc")]
    core_rates, core_jacobian = boresight_aligned_ideal_rates_and_jacobian(
        np.array([log_n_core, log_t_core, log_speed]), model=model
    )
    supra_rates, supra_jacobian = boresight_aligned_ideal_rates_and_jacobian(
        np.array([log_n_core + log_n_ratio, log_t_core + log_t_ratio, log_speed]),
        model=model,
    )
    # R = R_c(ln(n_c), ln(T_c), ln(v)) + R_s(ln(n_s), ln(T_s), ln(v)),
    # ln(T_s) = ln(T_c) + ln(T_s/T_c)
    # (T_c and T_s/T_c are independent fitting parameters)
    # likewise ln(n_s) = ln(n_c) + ln(n_s/n_c), with n_c and n_s/n_c
    # as independent fitting parameters
    jacobian = np.empty((len(core_rates), len(DUAL_STATE_KEYS)))
    # dR/dln(n_c) = dR_c/dln(n_c) + dR_s/dln(n_s), since
    # dln(n_s)/dln(n_c) = 1
    jacobian[:, DUAL_STATE_KEYS.index("Nc")] = (
        core_jacobian[:, 0] + supra_jacobian[:, 0]
    )
    # dR/dln(T_c) = dR_c/dln(T_c)
    #     + dR_s/dln(T_s) * dln(T_s)/dln(T_c)
    #   = dR_c/dln(T_c) + dR_s/dln(T_s) [since dln(T_s)/dln(T_c) = 1]
    jacobian[:, DUAL_STATE_KEYS.index("Tc")] = (
        core_jacobian[:, 1] + supra_jacobian[:, 1]
    )
    # dR/dln(v) = dR_c/dln(v) + dR_s/dln(v)
    jacobian[:, DUAL_STATE_KEYS.index("V")] = core_jacobian[:, 2] + supra_jacobian[:, 2]
    # dR/dln(n_s/n_c) = dR_s/dln(n_s), since
    # dln(n_s)/dln(n_s/n_c) = 1
    jacobian[:, DUAL_STATE_KEYS.index("Ns_Nc")] = supra_jacobian[:, 0]
    # dR/dln(T_s/T_c) = dR_s/dln(T_s) * dln(T_s)/dln(T_s/T_c)
    #   = dR_s/dln(T_s) [since dln(T_s)/dln(T_s/T_c) = 1]
    jacobian[:, DUAL_STATE_KEYS.index("Ts_Tc")] = supra_jacobian[:, 1]
    measured, measured_jacobian = simulate_deadtime_with_jacobian(
        core_rates + supra_rates, jacobian
    )
    return measured - count_rates, measured_jacobian
