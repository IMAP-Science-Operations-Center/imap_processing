"""
SWAPI deadtime correction.

The detector deadtime is ``tau = 183.7 ns``. Following Tsoulfanidis (1995),
p. 74, the true count rate ``n`` and measured rate ``g`` are related by
``n = g / (1 - g tau)`` (``correct_deadtime``). Rearranged for the forward model,
``g = n / (1 + n tau)`` (``simulate_deadtime``) converts the true model rate ``C^model``
to an observable rate.

This deadtime correction is often non-negligible in SWAPI data. It reaches 5% at
``C ~ 2.7 x 10^5 Hz``, a routine value for high-flux solar wind.
"""

import numpy as np
import numpy.typing as npt

SWAPI_DEADTIME_S = 183.7e-9


def deadtime_factor(true_rate: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Compute the ratio of "measured" to "true" coincidence rate.

    Parameters
    ----------
    true_rate : float or numpy.ndarray
        "True" coincidence rate in counts/s.

    Returns
    -------
    numpy.ndarray
        "Measured"/"true" ratio, in range (0, 1].
    """
    return 1.0 / (1.0 + SWAPI_DEADTIME_S * np.asarray(true_rate, dtype=float))


def simulate_deadtime(true_rate: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Compute the "measured" coincidence rate from the "true" one.

    This is the forward model of the deadtime, ``g = n / (1 + n tau)``.

    Parameters
    ----------
    true_rate : float or numpy.ndarray
        "True" coincidence rate in counts/s.

    Returns
    -------
    numpy.ndarray
        "Measured" coincidence rate in counts/s, below ``1 / SWAPI_DEADTIME_S``.
    """
    true_rate = np.asarray(true_rate, dtype=float)
    return true_rate * deadtime_factor(true_rate)


def simulate_deadtime_with_jacobian(
    true_rate: npt.NDArray[np.float64],
    jacobian: npt.NDArray[np.float64],
) -> tuple[npt.NDArray[np.float64], npt.NDArray[np.float64]]:
    """
    Compute the "measured" rate and its Jacobian from the "true" rate and its own.

    ``d(measured)/d(true) = deadtime_factor(true)**2`` so, each row of the Jacobian
    must be scaled accordingly.

    Parameters
    ----------
    true_rate : numpy.ndarray
        "True" coincidence rate in counts/s (n,).
    jacobian : numpy.ndarray
        Derivatives of ``true_rate`` w.r.t. some parameters (n, k).

    Returns
    -------
    measured_rate : numpy.ndarray
        "Measured" coincidence rate in counts/s (n,).
    jacobian : numpy.ndarray
        Derivatives of ``measured_rate`` w.r.t. the same parameters (n, k).
    """
    factor = deadtime_factor(true_rate)
    return true_rate * factor, jacobian * (factor**2)[:, np.newaxis]


def correct_deadtime(measured_rate: npt.ArrayLike) -> npt.NDArray[np.float64]:
    """
    Compute the "true" coincidence rate from the "measured" one.

    This is the deadtime correction ``n = g / (1 - g tau)``.

    Parameters
    ----------
    measured_rate : float or numpy.ndarray
        "Measured" coincidence rate in counts/s, below ``1 / SWAPI_DEADTIME_S``.

    Returns
    -------
    numpy.ndarray
        "True" coincidence rate in counts/s.
    """
    measured_rate = np.asarray(measured_rate, dtype=float)
    return measured_rate / (1.0 - SWAPI_DEADTIME_S * measured_rate)
