"""Shared helpers for fitting proton Maxwellians to SWAPI count rates."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import numpy.typing as npt
from scipy.optimize import OptimizeResult, least_squares

from imap_processing.swapi.constants import Species
from imap_processing.swapi.forward_model.maxwellian.builder import (
    MaxwellianModel,
    maxwellian_model,
)
from imap_processing.swapi.forward_model.response.calibration import (
    SwapiResponseCalibration,
)

MIN_INITIAL_DENSITY = 0.01
MAX_FIT_EVALUATIONS = 1000
MIN_R_SQUARED = 0.9


@dataclass(frozen=True)
class OneMinuteChunk:
    """
    Five consecutive sweeps: count rates and the conditions of each measurement.

    The data has shape (sweep=5, esa_step=62): only the 62 coarse steps are included.

    Attributes
    ----------
    count_rates : numpy.ndarray of float64, shape (sweep, esa_step)
        Coincidence count rates in counts per second.
    esa_voltages : numpy.ndarray of float64, shape (sweep, esa_step)
        ESA voltage magnitude of each measurement in volts.
    epochs : numpy.ndarray of int64, shape (sweep, esa_step)
        Time of each measurement in TT J2000 ns.
    inertial_to_swapi : numpy.ndarray of float64, shape (sweep, esa_step, 3, 3)
        Rotation from an inertial frame to the SWAPI frame at each measurement.
    """

    N_SWEEPS: ClassVar[int] = 5
    N_STEPS: ClassVar[int] = 62

    count_rates: npt.NDArray[np.float64]
    esa_voltages: npt.NDArray[np.float64]
    epochs: npt.NDArray[np.int64]
    inertial_to_swapi: npt.NDArray[np.float64]

    def __post_init__(self) -> None:
        """Check that every array has the shape documented above."""
        expected_shapes = {
            "count_rates": (self.N_SWEEPS, self.N_STEPS),
            "esa_voltages": (self.N_SWEEPS, self.N_STEPS),
            "epochs": (self.N_SWEEPS, self.N_STEPS),
            "inertial_to_swapi": (self.N_SWEEPS, self.N_STEPS, 3, 3),
        }
        for name, expected_shape in expected_shapes.items():
            shape = np.shape(getattr(self, name))
            if shape != expected_shape:
                raise ValueError(
                    f"OneMinuteChunk.{name} has shape {shape}, "
                    f"expected {expected_shape}"
                )


def proton_model(
    chunk: OneMinuteChunk,
    calibration: SwapiResponseCalibration,
    *,
    nospin: bool,
    window: slice = slice(None),
) -> MaxwellianModel:
    """
    Build the proton Maxwellian model of the ESA steps in a window of a chunk.

    Parameters
    ----------
    chunk : OneMinuteChunk
        Five sweeps of measurements.
    calibration : SwapiResponseCalibration
        Instrument calibration data.
    nospin : bool
        If True, model only the first sweep, whose conditions stand in for all
        five sweeps, for fitting the sweep-mean count rates. If False, model every
        sweep, for fitting the count rates of each sweep.
    window : slice, optional
        ESA steps to model. Defaults to all 62.

    Returns
    -------
    MaxwellianModel
        The model. Its rates have shape (n_window,) if ``nospin``, else the
        flattened shape of the window: (5*n_window,).
    """
    sweeps = slice(0, 1) if nospin else slice(None)
    return maxwellian_model(
        esa_voltages=np.ravel(chunk.esa_voltages[sweeps, window]),
        epochs=np.ravel(chunk.epochs[sweeps, window]),
        inertial_to_swapi=np.reshape(
            chunk.inertial_to_swapi[sweeps, window], (-1, 3, 3)
        ),
        species=Species.PROTON,
        calibration=calibration,
    )


def peak_window(count_rates: npt.NDArray[np.float64]) -> slice:
    """
    Find the steps within four steps of the sweep-mean peak.

    Parameters
    ----------
    count_rates : numpy.ndarray of float64, shape (sweep=5, esa_step=62)
        Coincidence count rates for the coarse steps in counts per second.

    Returns
    -------
    slice
        Slice for the target points.
    """
    expected_shape = (OneMinuteChunk.N_SWEEPS, OneMinuteChunk.N_STEPS)
    if count_rates.shape != expected_shape:
        raise ValueError(f"Expected shape {expected_shape}")

    half_width = 4
    sweep_mean_rates = count_rates.mean(axis=0)
    n_steps = sweep_mean_rates.shape[0]
    center = int(np.argmax(sweep_mean_rates))
    center = max(half_width, min(center, n_steps - half_width - 1))
    return slice(center - half_width, center + half_width + 1)


def boresight_aligned_ideal_rates_and_jacobian(
    x: npt.NDArray[np.float64],
    *,
    model: MaxwellianModel,
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the ideal rates of a Maxwellian flowing along the spin axis.

    Parameters
    ----------
    x : numpy.ndarray
        (ln density, ln temperature, ln speed) with density in cm^-3,
        temperature in K and speed in km/s (3,).
    model : MaxwellianModel
        Forward model.

    Returns
    -------
    rates : numpy.ndarray
        Ideal rates in counts/s (n,).
    jacobian : numpy.ndarray
        Derivatives of ``rates`` w.r.t. ``x`` (n, 3).
    """
    # TODO add a test for this using numerical derivative
    density, temperature, speed = np.exp(x)
    # spin axis is aligned with SWAPI y, and -y is approximately (heliocentric) radial
    velocity_inertial_sc = np.array([0.0, -speed, 0.0])
    rates, jacobian = model(float(density), float(temperature), velocity_inertial_sc)
    log_density_derivative = jacobian[:, 0]
    log_temperature_derivative = jacobian[:, 1]
    # d/d(ln speed) = speed d/d(speed) = -speed d/d(v_y)
    log_speed_derivative = -speed * jacobian[:, 3]
    return rates, np.stack(
        [log_density_derivative, log_temperature_derivative, log_speed_derivative],
        axis=-1,
    )


def least_squares_with_jacobian(
    residuals_and_jacobian: Callable[..., tuple[np.ndarray, np.ndarray]],
    x0: npt.NDArray[np.float64],
    **kwargs: Any,
) -> OptimizeResult:
    """
    Run ``scipy.optimize.least_squares`` for a function that provides Jacobians.

    The problem is that ``scipy.optimize.least_squares`` takes a separate function for
    the residuals and the Jacobian, but our forward model calculates them both in one
    go. The workaround is to cache the most recent evaluation and reuse it if the
    parameters remain the same.

    Parameters
    ----------
    residuals_and_jacobian : x -> (residuals, jacobians)
        The function that takes the model parameters ``x`` (n,) and provides the
        residuals (m,) and their Jacobians (m, n) w.r.t. ``x``.
    x0 : numpy.ndarray
        Initial state (n,).
    **kwargs : dict
        Extra arguments for ``scipy.optimize.least_squares``.

    Returns
    -------
    scipy.optimize.OptimizeResult
        The result of ``scipy.optimize.least_squares``.
    """
    last_evaluation: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    def evaluate(x: npt.NDArray[np.float64]) -> tuple[np.ndarray, np.ndarray]:
        """
        Return the residuals and jacobian, reusing the last evaluation.

        Parameters
        ----------
        x : numpy.ndarray
            The model parameters.

        Returns
        -------
        residuals : numpy.ndarray
            Residuals for model parameters ``x``.
        jacobian : numpy.ndarray
            Derivatives of the residuals w.r.t. ``x``.
        """
        key = x.tobytes()
        if key not in last_evaluation:
            last_evaluation.clear()
            last_evaluation[key] = residuals_and_jacobian(x)
        return last_evaluation[key]

    return least_squares(
        lambda x: evaluate(x)[0], x0, jac=lambda x: evaluate(x)[1], **kwargs
    )


def r_squared(
    model_rates: npt.NDArray[np.float64], observed_rates: npt.NDArray[np.float64]
) -> float:
    """
    Compute the R^2 of model rates against observed rates.

    Parameters
    ----------
    model_rates : numpy.ndarray
        Model rates in counts/s (n,).
    observed_rates : numpy.ndarray
        Observed rates in counts/s (n,).

    Returns
    -------
    float
        R^2, NaN if the observed rates are constant.
    """
    total = float(np.sum((observed_rates - observed_rates.mean()) ** 2))
    if not total > 0:
        return np.nan
    return float(1.0 - np.sum((model_rates - observed_rates) ** 2) / total)
