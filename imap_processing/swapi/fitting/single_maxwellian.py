"""Fit a single proton Maxwellian to SWAPI count rates."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from typing import NamedTuple

import numpy as np
import numpy.typing as npt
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
    simulate_deadtime,
    simulate_deadtime_with_jacobian,
)
from imap_processing.swapi.forward_model.response.measurement_species_response import (
    passband_center_speed,
)


class SingleNoSpinMaxwellianFit(NamedTuple):
    """
    Result of ``fit_single_maxwellian_no_spin``.

    Attributes
    ----------
    density : float
        Proton density in cm^-3.
    temperature : float
        Proton temperature in K.
    speed : float
        Spacecraft-frame bulk speed in km/s.
    r_squared : float
        R^2 of the sweep-mean rates in the peak window.
    """

    density: float
    temperature: float
    speed: float
    r_squared: float


class SingleSpinMaxwellianFit(NamedTuple):
    """
    Result of ``fit_single_maxwellian_with_spin``.

    Attributes
    ----------
    density : float
        Proton density in cm^-3.
    temperature : float
        Proton temperature in K.
    velocity : numpy.ndarray of float64, shape (3,)
        Inertial-frame bulk velocity in km/s.
    r_squared : float
        R^2 of the sweep-mean rates in the peak window.
    """

    density: float
    temperature: float
    velocity: npt.NDArray[np.float64]
    r_squared: float


def fit_single_maxwellian_no_spin(
    chunk: OneMinuteChunk,
    *,
    calibration: SwapiResponseCalibration,
) -> SingleNoSpinMaxwellianFit | None:
    """
    Fit the peak of the mean sweep with one proton Maxwellian along the spin axis.

    The temperature and speed tend to be about the same as the full fit accounting for
    spin, but the density can vary. This fit is ~5x faster to perform however, since the
    model is sweep-independent if there is no spin variation.

    Parameters
    ----------
    chunk : OneMinuteChunk
        The measurements to fit.
    calibration : SwapiResponseCalibration
        Instrument calibration data.

    Returns
    -------
    result : SingleNoSpinMaxwellianFit or None
        Fit result. None if the fit fails.
    """
    # select the points within the fitting window
    window = peak_window(chunk.count_rates)
    window_rates = chunk.count_rates.mean(axis=0)[window]
    window_model = proton_model(chunk, calibration, nospin=True, window=window)
    speeds = passband_center_speed(chunk.esa_voltages[0, window], Species.PROTON)

    # initial guess
    initial_speed = float(speeds[np.argmax(window_rates)])
    initial_temperature = max(60_000.0 * (initial_speed / 400.0) ** 2, 10_000)
    unit_rates = boresight_aligned_ideal_rates_and_jacobian(
        np.array([0.0, np.log(initial_temperature), np.log(initial_speed)]),
        model=window_model,
    )[0]
    unit_observed = simulate_deadtime(unit_rates)
    initial_density = max(
        float(window_rates @ unit_observed) / float(unit_observed @ unit_observed),
        MIN_INITIAL_DENSITY,
    )

    # optimize
    x0 = np.log([initial_density, initial_temperature, initial_speed])
    fit = least_squares_with_jacobian(
        partial(
            _no_spin_residuals_and_jacobian,
            window_model=window_model,
            window_rates=window_rates,
        ),
        x0=x0,
        method="lm",
        xtol=1e-4,
        x_scale=1.0,
        max_nfev=MAX_FIT_EVALUATIONS,
    )
    if not fit.success:
        return None
    log_density, log_temperature, log_speed = fit.x
    model_window_rates = fit.fun + window_rates

    result = SingleNoSpinMaxwellianFit(
        density=float(np.exp(log_density)),
        temperature=float(np.exp(log_temperature)),
        speed=float(np.exp(log_speed)),
        r_squared=r_squared(model_window_rates, window_rates),
    )
    return result


def fit_single_maxwellian_with_spin(
    chunk: OneMinuteChunk,
    *,
    calibration: SwapiResponseCalibration,
    seed: SingleNoSpinMaxwellianFit,
) -> SingleSpinMaxwellianFit | None:
    """
    Fit a single proton Maxwellian with an arbitrary velocity vector to the peak.

    This is similar to the L3a algorithm, but differs in that:

    - It uses the nospin fit for the initial guess.
    - It only fits to the points near the peak, because:
      - I-ALiRT measurements away from the peak are compressed.
      - In I-ALiRT, this algorithm is only used for low temperatures.
      - I-ALiRT cannot use the fine steps.
      - It may help avoid contamination from alphas.

    Parameters
    ----------
    chunk : OneMinuteChunk
        The measurements to fit.
    calibration : SwapiResponseCalibration
        Instrument calibration data.
    seed : SingleNoSpinMaxwellianFit
        Starting point for the fit.

    Returns
    -------
    SingleSpinMaxwellianFit or None
        Fit result, with the full bulk velocity vector. None if the fit fails.
    """
    # select the points within the fitting window
    window = peak_window(chunk.count_rates)
    fitter = _SpinFitter(
        window_model=proton_model(chunk, calibration, nospin=False, window=window),
        window_rates=chunk.count_rates[:, window],
    )

    # initial fit, starting with a spin-axis-aligned velocity
    start = _SpinFitState(
        density=seed.density,
        temperature=seed.temperature,
        velocity=np.array([0.0, -seed.speed, 0.0]),
    )
    initial = fitter.fit_from_starting_point(start)
    if initial is None:
        return None
    current_best = initial
    current_best_mse = fitter.mse(current_best)

    # repeat the fit as needed to avoid local minima in velocity
    for _ in range(6):
        mirrored = fitter.mirror_and_rescale_density(current_best)

        # stop if the mirrored state is much worse (10x the RMSE)
        if fitter.mse(mirrored) >= 10**2 * current_best_mse:
            break

        # perform the fit again from the mirrored point
        candidate = fitter.fit_from_starting_point(mirrored)
        if candidate is None:
            break
        candidate_mse = fitter.mse(candidate)

        # don't replace if it's not an improvement
        if candidate_mse > current_best_mse:
            break
        current_best = candidate
        current_best_mse = candidate_mse

    return SingleSpinMaxwellianFit(
        density=current_best.density,
        temperature=current_best.temperature,
        velocity=current_best.velocity,
        r_squared=fitter.r_squared_for_sweep_mean(current_best),
    )


def _no_spin_residuals_and_jacobian(
    x: npt.NDArray[np.float64],
    *,
    window_model: MaxwellianModel,
    window_rates: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the residuals and their Jacobian for the no-spin fit.

    Parameters
    ----------
    x : numpy.ndarray of shape (n,)
        Fitting state.
    window_model : MaxwellianModel
        The forward model for the measurements in the fitting window.
    window_rates : numpy.ndarray of float 64, dims (sweep, step)
        The coincidence rate measurements in the fitting window.

    Returns
    -------
    residuals : numpy.ndarray of shape (n,)
        Post-deadtime model minus observed rates in counts/s.
    jacobian : numpy.ndarray of shape (n, 3).
        Derivatives of ``residuals`` w.r.t. ``x``.
    """
    ideal, jacobian = boresight_aligned_ideal_rates_and_jacobian(x, model=window_model)
    measured, measured_jacobian = simulate_deadtime_with_jacobian(ideal, jacobian)
    return measured - window_rates, measured_jacobian


class _SpinFitState(NamedTuple):
    """
    Parameters of the spin fit at one point in parameter space.

    Attributes
    ----------
    density : float
        Proton density in cm^-3.
    temperature : float
        Proton temperature in K.
    velocity : numpy.ndarray of float64, shape (3,)
        Bulk velocity in the model's inertial frame in km/s.
    """

    density: float
    temperature: float
    velocity: npt.NDArray[np.float64]


@dataclass(frozen=True)
class _SpinFitter:
    """
    Spin fit of one Maxwellian to the measurements in the fitting window.

    Attributes
    ----------
    window_model : MaxwellianModel
        The forward model for the measurements in the fitting window.
    window_rates : numpy.ndarray of float64, shape (sweep, step)
        The coincidence rate measurements in the fitting window.
    """

    window_model: MaxwellianModel
    window_rates: npt.NDArray[np.float64]

    def fit_from_starting_point(self, start: _SpinFitState) -> _SpinFitState | None:
        """
        Run the least-squares fit from a starting point.

        Parameters
        ----------
        start : _SpinFitState
            Starting state.

        Returns
        -------
        _SpinFitState or None
            Fitted state. None if the fit fails.
        """
        fit = least_squares_with_jacobian(
            self.residuals_and_jacobian,
            x0=np.concatenate(
                [np.log([start.density, start.temperature]), start.velocity]
            ),
            method="lm",
            xtol=1e-4,
            x_scale=1.0,
            max_nfev=MAX_FIT_EVALUATIONS,
        )
        if not fit.success:
            return None
        return _SpinFitState(
            density=float(np.exp(fit.x[0])),
            temperature=float(np.exp(fit.x[1])),
            velocity=fit.x[2:],
        )

    def residuals_and_jacobian(
        self, x: npt.NDArray[np.float64]
    ) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
        """
        Compute the residuals of a Maxwellian with an arbitrary velocity vector.

        Parameters
        ----------
        x : numpy.ndarray of float64, shape (5,)
            (ln density, ln temperature, v_x, v_y, v_z) with density in cm^-3,
            temperature in K and velocity in the model's inertial frame in km/s.

        Returns
        -------
        residuals : numpy.ndarray of float64, shape (n,)
            Post-deadtime model minus observed rates in counts/s.
        jacobian : numpy.ndarray of float64, shape (n, 5)
            Derivatives of ``residuals`` w.r.t. ``x``.
        """
        ideal, jacobian = self.window_model(
            density=float(np.exp(x[0])),
            temperature=float(np.exp(x[1])),
            velocity_inertial_sc=x[2:],
        )
        measured, measured_jacobian = simulate_deadtime_with_jacobian(ideal, jacobian)
        return measured - self.window_rates.flatten(), measured_jacobian

    def mirror_and_rescale_density(self, state: _SpinFitState) -> _SpinFitState:
        """
        Compute the spin axis-mirrored state, with flipped velocity and refit density.

        Parameters
        ----------
        state : _SpinFitState
            Original state.

        Returns
        -------
        _SpinFitState
            The mirrored state.
        """
        # the spin axis is +Y, so mirroring about it flips x and z
        # this would have to be updated if the L3a code is to reuse this code
        mirrored_velocity = state.velocity * [-1.0, 1.0, -1.0]
        unit_rates = self.window_model(1.0, state.temperature, mirrored_velocity)[0]
        (mirrored_density,) = curve_fit(
            lambda unit_rate, density: simulate_deadtime(density * unit_rate),
            unit_rates,
            self.window_rates.flatten(),
            p0=[1.0],
            bounds=([MIN_INITIAL_DENSITY], [np.inf]),
        )[0]
        return _SpinFitState(
            density=float(mirrored_density),
            temperature=state.temperature,
            velocity=mirrored_velocity,
        )

    def mse(self, state: _SpinFitState) -> float:
        """
        Compute the mean square error.

        Compares the deadtime-corrected model count rates to the observed count rates,
        within the fitting window only. Does NOT average over sweeps.

        Parameters
        ----------
        state : _SpinFitState
            State to evaluate.

        Returns
        -------
        float
            Mean square error (counts/s)^2.
        """
        residuals = self._model_rates(state) - self.window_rates.flatten()
        return float(np.mean(residuals**2))

    def r_squared_for_sweep_mean(self, state: _SpinFitState) -> float:
        """
        Compute the R^2 of the sweep-mean model rates against the sweep-mean rates.

        Parameters
        ----------
        state : _SpinFitState
            State to evaluate.

        Returns
        -------
        float
            The R^2 value.
        """
        model_rates = self._model_rates(state).reshape(self.window_rates.shape)
        return r_squared(
            model_rates=np.mean(model_rates, axis=0),
            observed_rates=np.mean(self.window_rates, axis=0),
        )

    def _model_rates(self, state: _SpinFitState) -> npt.NDArray[np.float64]:
        """
        Compute the post-deadtime model rates for a state.

        Parameters
        ----------
        state : _SpinFitState
            State to evaluate.

        Returns
        -------
        numpy.ndarray of float64, shape (sweep * step,)
            Post-deadtime model rates in counts/s, flattened like the window.
        """
        ideal = self.window_model(
            density=state.density,
            temperature=state.temperature,
            velocity_inertial_sc=state.velocity,
        )[0]
        return simulate_deadtime(ideal)
