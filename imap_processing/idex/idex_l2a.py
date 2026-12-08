"""
Perform IDEX L2a Processing.

Examples
--------
.. code-block:: python

    from imap_processing.idex.idex_l1a import PacketParser
    from imap_processing.idex.idex_l1b import idex_l1b
    from imap_processing.idex.idex_l2a import idex_l2a

    l0_file = "imap_processing/tests/idex/imap_idex_l0_sci_20231214_v001.pkts"
    l1a_data = PacketParser(l0_file)
    l1b_data = idex_l1b(l1a_data)
    l2a_data = idex_l2a(l1b_data)
    write_cdf(l2a_data)
"""

import logging

import numpy as np
import pandas as pd
import xarray as xr
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import curve_fit, root_scalar
from scipy.signal import butter, detrend, filtfilt, find_peaks
from scipy.stats import exponnorm

from imap_processing import imap_module_directory
from imap_processing.idex import idex_constants
from imap_processing.idex.idex_constants import SPICE_ARRAYS
from imap_processing.idex.idex_event_flags import ALL_FLAG_NAMES
from imap_processing.idex.idex_utils import (
    calculate_baseline_and_rms,
    get_idex_attrs,
    setup_dataset,
)

logger = logging.getLogger(__name__)


def load_calibration_files(ancillary_files: dict) -> tuple[NDArray, NDArray]:
    """
    Load calibration files for IDEX L2A processing.

    Parameters
    ----------
    ancillary_files : dict
        Dictionary containing paths to calibration files.

    Returns
    -------
    numpy.ndarray
        Calibration parameters for the rise time function.
    numpy.ndarray
        Calibration parameters for the charge yield function.
    """
    # Load calibration coefficients from ancillary files
    t_rise_params = pd.read_csv(
        ancillary_files["l2a-calibration-curve-t-rise"], skiprows=1, header=None
    ).values.flatten()[:8]
    yield_params = pd.read_csv(
        ancillary_files["l2a-calibration-curve-yield-params"], skiprows=1, header=None
    ).values.flatten()[:8]
    return t_rise_params, yield_params


def idex_l2a(l1b_dataset: xr.Dataset, ancillary_files: dict) -> xr.Dataset:
    """
    Will process IDEX l1b data to create l2a data products.

    This will use fits to estimate the total impact charge for the Ion Grid and two
    target signals.

    Calculate mass scales for each event using the TOF high arrays (best quality of the
    3 gain stages).
    The TOF peaks are fitted to EMG curves to determine total intensity, max amplitude,
    and signal quality.

    Saturated waveforms are not fitted. Their fit products contain NaN values;
    unsaturated channels in the same event are processed independently.

    Parameters
    ----------
    l1b_dataset : xarray.Dataset
        IDEX L1b dataset to process, including the per-event waveform baseline
        and RMS statistics.
    ancillary_files : dict
        Ancillary files containing calibration coefficients needed to estimate
        velocity and mass of the dust particles.

    Returns
    -------
    l1b_dataset : xarray.Dataset
        The``xarray`` dataset containing the science data and supporting metadata.
    """
    # Get attributes
    idex_attrs = get_idex_attrs("l2a")
    logger.info(
        f"Running IDEX L2A processing on dataset: {l1b_dataset.attrs['Logical_source']}"
    )
    t_rise_params, yield_params = load_calibration_files(ancillary_files)

    tof_high = l1b_dataset["TOF_High"]
    hs_time = l1b_dataset["time_high_sample_rate"]
    ls_time = l1b_dataset["time_low_sample_rate"]

    # Load an array of known masses of ions
    atomic_masses_path = f"{imap_module_directory}/idex/atomic_masses.csv"
    atomic_masses = pd.read_csv(atomic_masses_path)
    masses = atomic_masses["Mass"]
    _stretches, _shifts, mass_scales = time_to_mass(tof_high.data, hs_time.data, masses)

    # TODO use correct fillval
    mass_scales_da = xr.DataArray(
        name="mass_scale",
        data=mass_scales,
        dims=("epoch", "time_high_sample_rate_index"),
        attrs=idex_attrs.get_variable_attributes("mass_scale"),
    )
    snr = calculate_snr(
        tof_high,
        hs_time,
        l1b_dataset["tof_high_baseline"],
        l1b_dataset["tof_high_rms"],
    )
    # Find peaks for each event. The peaks represent a TOF of an ion.
    # Peaks_2d is a list of variable-length arrays
    peaks_2d = [find_peaks(tof, prominence=0.01)[0] for tof in tof_high]
    kappa = calculate_kappa(mass_scales, peaks_2d)
    # Empty peak lists keep saturated TOF waveforms out of the peak fitter.
    for event in np.flatnonzero(l1b_dataset["tof_high_saturation_flag"].data == 1):
        peaks_2d[event] = np.array([], dtype=int)

    # Analyze peaks for estimating dust composition
    peak_fits_params, area_under_fits, fit_chisqr, fit_redchi = xr.apply_ufunc(
        analyze_peaks,
        tof_high,
        hs_time,
        mass_scales_da,
        np.arange(len(peaks_2d)),
        kwargs={"peaks_2d": peaks_2d},
        input_core_dims=[
            ["time_high_sample_rate_index"],
            ["time_high_sample_rate_index"],
            ["time_high_sample_rate_index"],
            [],
        ],
        output_core_dims=[
            ["mass_index", "peak_fit_parameters_index"],
            ["mass_index"],
            ["mass_index"],
            ["mass_index"],
        ],
        vectorize=True,
        keep_attrs=True,
    )
    peak_fits_params.attrs = idex_attrs.get_variable_attributes(
        "tof_peak_fit_parameters"
    )
    area_under_fits.attrs = idex_attrs.get_variable_attributes(
        "tof_peak_area_under_fit"
    )
    fit_chisqr.attrs = idex_attrs.get_variable_attributes("tof_peak_chi_squared")
    fit_redchi.attrs = idex_attrs.get_variable_attributes(
        "tof_peak_reduced_chi_squared"
    )

    area_under_fits.rename("tof_peak_area_under_fit")
    peak_fits_params.rename("tof_peak_fit_parameters")
    fit_chisqr.rename("tof_peak_chi_squared")
    fit_redchi.rename("tof_peak_reduced_chi_squared")
    # Create l2a Dataset
    prefixes = ["time_low_sample", "time_high_sample"]
    data_vars = {
        "tof_peak_fit_parameters": peak_fits_params,
        "tof_peak_area_under_fit": area_under_fits,
        "mass_scale": mass_scales_da,
        "tof_peak_chi_square": fit_chisqr,
        "tof_peak_reduced_chi_square": fit_redchi,
    }

    l2a_dataset = setup_dataset(
        l1b_dataset, prefixes + SPICE_ARRAYS, idex_attrs, data_vars
    )

    # Preserve event classification and saturation flags for the event-level L2A
    # products. Unsaturated waveforms are fitted even for non-dust events.
    for flag_name in ALL_FLAG_NAMES:
        if flag_name in l1b_dataset:
            l2a_dataset[flag_name] = l1b_dataset[flag_name].copy()
            l2a_dataset[flag_name].attrs = idex_attrs.get_variable_attributes(flag_name)

    for waveform in ["Target_Low", "Target_High", "Ion_Grid"]:
        baseline = l1b_dataset[f"{waveform.lower()}_baseline"]
        # Get the dust mass estimates and fit results
        fit_results = xr.apply_ufunc(
            estimate_dust_mass,
            ls_time,
            l1b_dataset[waveform],
            False,
            waveform,
            l1b_dataset[f"{waveform.lower()}_saturation_flag"],
            baseline,
            input_core_dims=[
                ["time_low_sample_rate_index"],
                ["time_low_sample_rate_index"],
                [],
                [],
                [],
                [],
            ],
            output_core_dims=[
                ["target_fit_parameter_index"],
                [],
                [],
                [],
                ["time_low_sample_rate_index"],
                [],
            ],
            vectorize=True,
            output_dtypes=[np.float64] * 6,
            keep_attrs=True,
        )
        rise_time_10_90 = xr.apply_ufunc(
            calculate_rise_time_10_90,
            fit_results[0],
            input_core_dims=[["target_fit_parameter_index"]],
            output_core_dims=[[]],
            vectorize=True,
            output_dtypes=[np.float64],
        )
        # Targets use the fitted 10-90% interval; Ion Grid retains charge ratios.
        if waveform == "Ion_Grid":
            velocity_mass_results = xr.apply_ufunc(
                calculate_ion_grid_velocity_and_mass,
                fit_results[1],
                l2a_dataset["target_high_impact_charge"],
                l2a_dataset["target_low_impact_charge"],
                l2a_dataset["target_high_saturation_flag"],
                l2a_dataset["target_low_saturation_flag"],
                l2a_dataset["ion_grid_saturation_flag"],
                output_core_dims=[[], []],
                vectorize=True,
                output_dtypes=[np.float64, np.float64],
                keep_attrs=True,
                kwargs={"yield_params": yield_params},
            )
        else:
            velocity_mass_results = xr.apply_ufunc(
                calculate_velocity_and_mass,
                fit_results[1],  # signal amplitude
                rise_time_10_90,
                output_core_dims=[[], []],
                vectorize=True,
                output_dtypes=[np.float64, np.float64],
                keep_attrs=True,
                kwargs={"t_rise_params": t_rise_params, "yield_params": yield_params},
            )

        waveform_name = waveform.lower()
        output_vars = {
            f"{waveform_name}_fit_parameters": fit_results[0],
            f"{waveform_name}_impact_charge": fit_results[1],
            f"{waveform_name}_rise_time_10_90": rise_time_10_90,
            f"{waveform_name}_impact_charge_time": fit_results[5],
            f"{waveform_name}_velocity_estimate": velocity_mass_results[0],
            f"{waveform_name}_dust_mass_estimate": velocity_mass_results[1],
            # Same as impact_charge for now
            f"{waveform_name}_chi_squared": fit_results[2],
            f"{waveform_name}_reduced_chi_squared": fit_results[3],
            f"{waveform_name}_fit_results": fit_results[4],
        }
        # Add variables to dataset with attrs
        for name, data in output_vars.items():
            l2a_dataset[name] = data
            l2a_dataset[name].attrs = idex_attrs.get_variable_attributes(name)

    l2a_dataset["mass"] = mass_scales_da
    l2a_dataset["mass"].attrs = idex_attrs.get_variable_attributes("mass")

    l2a_dataset["tof_peak_kappa"] = xr.DataArray(
        kappa,
        dims="epoch",
        attrs=idex_attrs.get_variable_attributes("tof_peak_kappa"),
    )
    l2a_dataset["tof_snr"] = xr.DataArray(
        snr,
        dims="epoch",
        attrs=idex_attrs.get_variable_attributes("tof_snr"),
    )
    # Add index and label arrays
    l2a_dataset["mass_index"] = xr.DataArray(
        name="mass_index",
        data=np.arange(len(area_under_fits[0])),
        dims="mass_index",
        attrs=idex_attrs.get_variable_attributes("mass_index", check_schema=False),
    )
    l2a_dataset["peak_fit_parameter_index"] = xr.DataArray(
        name="peak_fit_parameter_index",
        data=np.arange(len(l2a_dataset["tof_peak_fit_parameters"][0][0])),
        dims="peak_fit_parameter_index",
        attrs=idex_attrs.get_variable_attributes(
            "peak_fit_parameter_index", check_schema=False
        ),
    )
    l2a_dataset["target_fit_parameter_index"] = xr.DataArray(
        name="target_fit_parameter_index",
        data=np.arange(5),
        dims="target_fit_parameter_index",
        attrs=idex_attrs.get_variable_attributes(
            "target_fit_parameter_index", check_schema=False
        ),
    )
    l2a_dataset["mass_labels"] = xr.DataArray(
        name="mass_labels",
        data=l2a_dataset.mass_index.astype(str),
        dims="mass_index",
        attrs=idex_attrs.get_variable_attributes("mass_labels", check_schema=False),
    )
    l2a_dataset["peak_fit_parameter_labels"] = xr.DataArray(
        name="peak_fit_parameter_labels",
        data=np.array(["mu", "sigma", "lambda"]),
        dims="peak_fit_parameter_index",
        attrs=idex_attrs.get_variable_attributes(
            "peak_fit_parameter_labels", check_schema=False
        ),
    )
    l2a_dataset["target_fit_parameter_labels"] = xr.DataArray(
        name="target_fit_parameter_labels",
        data=np.array(
            [
                "time_of_impact",
                "constant_offset",
                "amplitude",
                "rise_time",
                "discharge_time",
            ]
        ),
        dims="target_fit_parameter_index",
        attrs=idex_attrs.get_variable_attributes(
            "target_fit_parameter_labels", check_schema=False
        ),
    )

    _mask_saturated_derived_estimates(l2a_dataset)

    _mask_non_science_derived_estimates(l2a_dataset)

    # TOF / Mass-spec Fitting
    l2a_dataset["tof_peak_area_under_fit"].data = np.full(
        l2a_dataset["tof_peak_area_under_fit"].shape, np.nan
    )

    l2a_dataset["tof_peak_chi_square"].data = np.full(
        l2a_dataset["tof_peak_chi_square"].shape, np.nan
    )

    l2a_dataset["tof_peak_fit_parameters"].data = np.full(
        l2a_dataset["tof_peak_fit_parameters"].shape, np.nan
    )

    l2a_dataset["tof_peak_kappa"].data = np.full(
        l2a_dataset["tof_peak_kappa"].shape, np.nan
    )

    l2a_dataset["tof_peak_reduced_chi_square"].data = np.full(
        l2a_dataset["tof_peak_reduced_chi_square"].shape, np.nan
    )

    l2a_dataset["tof_snr"].data = np.full(l2a_dataset["tof_snr"].shape, np.nan)

    l2a_dataset["mass"].data = np.full(l2a_dataset["mass"].shape, np.nan)

    l2a_dataset["mass_scale"].data = np.full(l2a_dataset["mass_scale"].shape, np.nan)
    # End NaN block

    logger.info("IDEX L2A science data processing completed.")
    l2a_dataset.attrs.update(idex_attrs.get_global_attributes("imap_idex_l2a_sci"))
    return l2a_dataset


def _mask_non_science_derived_estimates(l2a_dataset: xr.Dataset) -> None:
    """Mask velocity and mass estimates for non-science events.

    Fits and fitted charges remain available for diagnostics in all instrument
    modes. The six derived velocity and mass estimates are only valid for
    events classified as Science Events.

    Parameters
    ----------
    l2a_dataset : xarray.Dataset
        L2A dataset containing the Science Event flag and derived estimates.
    """
    if "science_event_flag" not in l2a_dataset:
        logger.debug(
            "Science event flag is not present; skipping non-science estimate masking."
        )
        return

    science_event = l2a_dataset["science_event_flag"] == 1
    for waveform_name in ("target_low", "target_high", "ion_grid"):
        for estimate_name in (
            f"{waveform_name}_velocity_estimate",
            f"{waveform_name}_dust_mass_estimate",
        ):
            l2a_dataset[estimate_name] = l2a_dataset[estimate_name].where(science_event)


def _mask_saturated_derived_estimates(l2a_dataset: xr.Dataset) -> None:
    """Mask fitted charges and derived estimates for saturated waveforms.

    Saturated waveforms are skipped during fitting. Impact charge, 10-90% rise
    time, velocity, and mass estimates are not scientifically valid when their
    source waveform is saturated.

    Parameters
    ----------
    l2a_dataset : xarray.Dataset
        L2A dataset containing waveform saturation flags and derived estimates.
    """
    for waveform_name in ("target_low", "target_high", "ion_grid"):
        saturation_flag = f"{waveform_name}_saturation_flag"
        if saturation_flag not in l2a_dataset:
            raise KeyError(
                f"Required L2A saturation flag is missing: {saturation_flag}"
            )
        invalid = l2a_dataset[saturation_flag] == 1
        for estimate_name in (
            f"{waveform_name}_impact_charge",
            f"{waveform_name}_rise_time_10_90",
            f"{waveform_name}_impact_charge_time",
            f"{waveform_name}_velocity_estimate",
            f"{waveform_name}_dust_mass_estimate",
        ):
            l2a_dataset[estimate_name] = l2a_dataset[estimate_name].where(~invalid)


def calculate_rise_time_10_90(fit_parameters: NDArray) -> float:
    """Calculate the fitted leading-edge 10-90 percent rise time.

    Measures how long the leading edge takes to go from 10 percent to 90 percent
    of the peak excursion. It works on the fitted curve, not the raw samples.

    The thresholds are fractions of the pulse excursion from its fitted baseline
    to its analytic extremum. Normalizing the pulse removes its offset, amplitude,
    and polarity, so negative Ion Grid pulses use the same definition. Threshold
    crossings are solved on the continuous leading edge, not on the waveform
    sample grid.

    Parameters
    ----------
    fit_parameters : numpy.ndarray
        Parameters [time_of_impact, constant_offset, amplitude, rise_time,
        discharge_time]. Times are in microseconds and charges are in pC.

    Returns
    -------
    float
        Time from the 10 percent crossing to the 90 percent crossing, in
        microseconds. NaN for an unavailable, flat, or invalid fit.
    """
    if (
        not np.all(np.isfinite(fit_parameters))
        or fit_parameters[2] == 0
        or np.any(fit_parameters[3:] <= 0)
    ):
        return np.nan

    rise, decay = fit_parameters[3:]
    peak_delay = rise * np.log1p(decay / rise)
    peak_rise = -np.expm1(-peak_delay / rise)

    # Solve in units of peak_delay to keep tolerances independent of units
    # and avoid subtracting nearly equal absolute crossing times.
    try:
        thresh10, thresh90 = (
            root_scalar(
                lambda fraction, level: (
                    -np.expm1(-fraction * peak_delay / rise)
                    / peak_rise
                    * np.exp((1 - fraction) * peak_delay / decay)
                    - level
                ),
                args=(level,),
                bracket=[0.0, 1.0],
                method="brentq",
            ).root
            for level in (0.1, 0.9)
        )
    except (ValueError, RuntimeError) as e:
        logger.warning(
            f"Unable to calculate 10-90 rise time for rise time {rise} and "
            f"discharge time {decay}: {e}. Returning nan."
        )
        return np.nan

    rise_time_10_90 = float((thresh90 - thresh10) * peak_delay)
    return rise_time_10_90 if np.isfinite(rise_time_10_90) else np.nan


def calculate_velocity_and_mass(
    sig_amp: float, t_rise: float, t_rise_params: np.ndarray, yield_params: np.ndarray
) -> tuple[float, float]:
    """
    Calculate velocity and mass estimates.

    The fitted target signals are used to generate IDEX’s specific charge yield as a
    function of the impact speed. The calibration curve is fitted with a
    segmented power law distribution. The charge yield curve enables the mass of
    the dust particle to be estimated from the total charge it generates on the target.

    Parameters
    ----------
    sig_amp : float
        Signal amplitude (pC).
    t_rise : float
        Leading-edge 10-90 percent rise time from the target fit (us).
    t_rise_params : np.ndarray
        Calibration parameters for rise time (us).
    yield_params : np.ndarray
        Calibration parameters for yield.

    Returns
    -------
    v_est : float
        Estimated velocity.
    mass_est : float
        Estimated mass.
    """
    v_est = invert_rise_time_to_velocity(t_rise, t_rise_params)
    if not np.isfinite(v_est):
        return np.nan, np.nan

    return v_est, calculate_mass_from_velocity(sig_amp, v_est, yield_params)


def calculate_ion_grid_velocity_and_mass(
    ion_grid_charge: float,
    target_high_charge: float,
    target_low_charge: float,
    target_high_saturated: int,
    target_low_saturated: int,
    ion_grid_saturated: int,
    yield_params: np.ndarray,
) -> tuple[float, float]:
    """Estimate Ion Grid velocity and mass from the best target charge.

    Target High is preferred when it is unsaturated. Target Low is used only
    when Target High is saturated or has no finite fitted charge. If both
    target channels are saturated, or Ion Grid is saturated, both estimates
    are invalid. Fractional Ion Grid-to-target charge ratios outside the
    inclusive range [0.01, 1.0] also invalidate both estimates. The velocity
    calibration uses the charge ratio expressed as a percentage.

    Parameters
    ----------
    ion_grid_charge : float
        Fitted Ion Grid impact charge in pC.
    target_high_charge, target_low_charge : float
        Fitted target impact charges in pC.
    target_high_saturated, target_low_saturated, ion_grid_saturated : int
        Saturation flags for the corresponding channels.
    yield_params : numpy.ndarray
        Charge-yield calibration parameters.

    Returns
    -------
    tuple[float, float]
        Ion Grid velocity in km/s and mass in kg.
    """
    if int(ion_grid_saturated) == 1:
        return np.nan, np.nan

    target_charge = np.nan
    if int(target_high_saturated) == 0 and np.isfinite(target_high_charge):
        target_charge = float(target_high_charge)
    elif int(target_low_saturated) == 0 and np.isfinite(target_low_charge):
        target_charge = float(target_low_charge)

    if not (np.isfinite(ion_grid_charge) and np.isfinite(target_charge)):
        return np.nan, np.nan
    target_charge = abs(target_charge)
    ion_grid_charge = abs(float(ion_grid_charge))
    if target_charge <= 0.0 or ion_grid_charge <= 0.0:
        return np.nan, np.nan

    charge_ratio = ion_grid_charge / target_charge
    if not 0.01 <= charge_ratio <= 1.0:
        return np.nan, np.nan

    # The empirical velocity calibration expects percent, not a fractional ratio.
    velocity_estimate = (
        idex_constants.ION_GRID_VELOCITY_SCALE
        * (100.0 * charge_ratio) ** idex_constants.ION_GRID_VELOCITY_EXPONENT
        + idex_constants.ION_GRID_VELOCITY_OFFSET
    )
    mass_estimate = calculate_mass_from_velocity(
        target_charge, velocity_estimate, yield_params
    )
    return velocity_estimate, mass_estimate


def calculate_mass_from_velocity(
    sig_amp: float, velocity_estimate: float, yield_params: np.ndarray
) -> float:
    """Calculate dust mass from fitted charge and an estimated velocity.

    Parameters
    ----------
    sig_amp : float
        Fitted signal amplitude in pC.
    velocity_estimate : float
        Estimated impact velocity in km/s.
    yield_params : numpy.ndarray
        Charge-yield calibration parameters.

    Returns
    -------
    float
        Estimated dust mass in kg.
    """
    if not np.isfinite(sig_amp) or not np.isfinite(velocity_estimate):
        return np.nan

    log_a_y: float = float(yield_params[0])
    yield_val = 10 ** log_smooth_powerlaw(
        np.log10(velocity_estimate), log_a_y, yield_params[1:]
    )
    sig_amp_coulombs = sig_amp * idex_constants.PICOCOULOMB_TO_COULOMB
    mass_est = sig_amp_coulombs / yield_val

    return mass_est


def invert_rise_time_to_velocity(t_rise: float, t_rise_params: np.ndarray) -> float:
    """
    Invert the rise-time calibration to estimate impact velocity.

    The rise-time calibration is defined in the forward direction as
    rise_time = f(velocity). This helper numerically inverts that relation to recover
    velocity from a fitted rise time.

    Parameters
    ----------
    t_rise : float
        Fitted target 10-90 percent rise time in microseconds.
    t_rise_params : np.ndarray
        Calibration parameters for the forward rise-time curve
        [A, a1, a2, a3, vb, vc, k, m].

    Returns
    -------
    float
        Estimated impact velocity in km/s, or NaN if the inversion fails.
    """
    if not np.isfinite(t_rise) or t_rise <= 0.0:
        logger.error(
            "Unable to calculate velocity estimate from rise time %.6g. "
            "Rise time must be finite and positive. Returning nan.",
            t_rise,
        )
        return np.nan

    log_a_t: float = float(t_rise_params[0])
    target_log_t_rise = np.log10(t_rise)
    try:
        root = root_scalar(
            lambda log_v: (
                log_smooth_powerlaw(log_v, log_a_t, t_rise_params[1:])
                - target_log_t_rise
            ),
            bracket=[-1, 2],
            method="brentq",
        )
        return 10**root.root
    except Exception:
        logger.error(
            "Unable to calculate velocity estimate from rise time %.6g. "
            "The rise-time calibration inversion failed. Returning nan.",
            t_rise,
        )
        return np.nan


def log_smooth_powerlaw(log_v: float, log_a: float, params: np.ndarray) -> float:
    """
    Define a smoothly transitioning power law used by the IDEX calibration curves.

    This helper is used in two ways:
    - rise-time calibration: log10(velocity [km/s]) to log10(rise_time [us])
    - yield calibration: log10(velocity [km/s]) to log10(charge_yield [C/kg])

    Parameters
    ----------
    log_v : float
        The log10 input to the calibration curve.
        This is log10(velocity [km/s]) for both the rise-time and yield cases.
    log_a : float
        Log10 of the calibration scale factor A.
    params : np.ndarray
        Calibration parameters for the power law
        [a1, a2, a3, vb, vc, k, m].

    Returns
    -------
    float
        The calibrated log10 output.
        This is either log10(rise_time [us]) for the rise-time case or
        log10(charge_yield [C/kg]) for the yield case.
    """
    # Unpack the rest of the calibration parameters
    # a1, a2, and a3 are the power law exponents for the low, medium, and high-velocity
    # segments.
    # vb and vc are the characteristic speeds where the slope transition happens, and k
    # setting the sharpness of the transitions.
    a1, a2, a3, vb, vc, k, _m = params
    v = 10**log_v
    base = log_a + a1 * log_v
    transition1 = (1 + (v / vb) ** k) ** ((a2 - a1) / k)
    transition2 = (1 + (v / vc) ** k) ** ((a3 - a2) / k)
    return base + np.log10(transition1 * transition2)


def time_to_mass(
    tof_high: np.ndarray, high_sampling_time: np.ndarray, masses: np.ndarray
) -> tuple[NDArray, NDArray, NDArray]:
    """
    Calculate a mass scale for each TOF array in 'TOF_high'.

    1) Make a vector with all zeros and a length of 8189, same as the TOF length: t_i
    2) Calculate the times when each input mass should appear in the TOF data: t_calc
        for each mass, calculate a time using this formula:

            t_calc = t_offset + stretch_factor*sqrt(mass)

            t_offset is the time offset (ns)
            stretch factor (ns)

        Then and set the value at the index of t_i that is closest to each of the
        t_calcs to 1, the rest stay zero.
    3) Calculate the cross-correlation with the original TOF.
        The max will give you the best lag (t_offset) for a given stretch_factor.
    4) Choose the stretch_factor that has the highest correlation

    Parameters
    ----------
    tof_high : numpy.ndarray
        The time of flight array for one dust event. Shape is
        (epoch, high_time_sample_rate).
    high_sampling_time : numpy.ndarray
        The high sampling time array for one dust event. Shape is
        (epoch, high_time_sample_rate).
    masses : np.ndarray
        Array of known masses of ions. Shape is (21,).

    Returns
    -------
    numpy.ndarray
        Best stretch value per event(adjusts scale).
    numpy.ndarray
        Best shift value per event (shifts scale left or right).
    numpy.ndarray
        Estimated mass for each time per event (after the time has been aligned using
        the best t_offset and stretch_factor).
    """
    # Create an array of random stretches
    # eventually, the stretch_factor used to create the highest correlation is used to
    # align the time
    min_stretch = 1400
    random_stretches = np.linspace(min_stretch, min_stretch + 100, 10)

    # Normalize time so start time is zero.
    # This is necessary to find the correct time offset
    time = high_sampling_time - high_sampling_time[:, 0:1]

    # Start with a time offset of 0
    t_offset = 0
    shift = np.zeros((len(random_stretches), len(tof_high)))
    correlation = np.zeros_like(shift)
    # Step 1
    t_i = np.zeros((len(random_stretches), len(tof_high[0])))
    # Step 2
    t_calc = t_offset + random_stretches[:, np.newaxis] * np.sqrt(np.array(masses))
    for i in range(len(random_stretches)):
        # Round every calculated time to the nearest int
        t_calc_int = np.round(t_calc[i]).astype(int)
        # Set values of t_i to 1 at the rounded calculated times if the time is less
        # than the length of t_i
        # E.g., if t_calc_int[0] = 5 then t_i[5] = 1.
        t_i[i, t_calc_int[t_calc_int < len(t_i[0])]] = 1
        # Step 3
        # Cross-correlate t_i with TOF
        # T_i simulates peaks at the times expected from the formula above,
        # when this is cross correlated with the actual time of flight array with
        # The measured peaks, we can measure the lags between them.
        for j in range(len(tof_high)):
            cross_correlation = np.correlate(t_i[i], tof_high[j], mode="full")
            if np.all(cross_correlation == 0):
                logger.warning(
                    "There are no correlations found between the TOF array "
                    "and the expected mass times array. The resulting mass scale "
                    "may be inaccurate."
                )
            # Find the lag corresponding to the maximum correlation
            # Represents the time lag from where the arrays are most correlated

            # When np.correlate mode is 'full', it returns the convolution at each
            # point of overlap, with an output shape of (N+M-1,) where N and M are the
            # lengths of the input arrays. The center point or zero lag is at index
            # len(M) - 1. Positions before this are negative lags, and
            # positions after are positive lags.
            middle = len(t_i[0]) - 1
            shift[i, j] = np.argmax(cross_correlation) - middle
            correlation[i, j] = np.max(cross_correlation)

    # Calculate the estimated mass for each time (after the time has been aligned using
    # the best t_offset and stretch_factor and converted to seconds).
    # Step 4
    # Gets the best shift in seconds (shift is currently in number of samples)
    best_shift = (
        idex_constants.FM_SAMPLING_RATE
        * shift[np.argmax(correlation, axis=0), np.arange(len(shift[0]))]
    )
    # Get the best stretch in seconds
    best_stretch = (
        idex_constants.NS_TO_S * random_stretches[np.argmax(correlation, axis=0)]
    )

    mass_scale = (
        (time * idex_constants.US_TO_S - best_shift[:, np.newaxis])
        / best_stretch[:, np.newaxis]
    ) ** 2

    return best_stretch, best_shift, mass_scale


def calculate_kappa(mass_scales: np.ndarray, peaks_2d: list) -> NDArray:
    """
    Calculate the kappa value for each mass scale.

    Kappa represents the difference between the observed mass peaks and their
    expected integer values in the calculated mass scale. The value ranges between zero
    and one. A kappa value closer to zero indicates a better accuracy of the mass scale.

    Parameters
    ----------
    mass_scales : xarray.DataArray
        Array containing the masses at each time value for each dust event.
    peaks_2d : list
        A Nested list of tof peak indices.

    Returns
    -------
    numpy.ndarray
        Average distance from the assigned peak to the nearest integer value.
    """
    #  Find the average deviation between each TOF peak's assigned mass value and its
    #  nearest decimal value per spectrum.
    kappas = np.asarray(
        [
            np.mean(mass_scale[peaks] - np.round(mass_scale[peaks]))
            for mass_scale, peaks in zip(mass_scales, peaks_2d, strict=False)
        ]
    )
    return kappas


def calculate_snr(
    tof_high: xr.DataArray,
    hs_time: xr.DataArray,
    baseline: xr.DataArray | NDArray | None = None,
    rms: xr.DataArray | NDArray | None = None,
) -> NDArray:
    """
    Calculate the signal-to-noise ratio.

    Parameters
    ----------
    tof_high : xarray.DataArray
        The time of flight array.
    hs_time : xarray.DataArray
        The high sampling time array.
    baseline : xarray.DataArray or numpy.ndarray or None
        Per-event L1b mean baseline. Calculated from the first 3 microseconds
        when baseline or rms is omitted in standalone calls.
    rms : xarray.DataArray or numpy.ndarray or None
        Per-event L1b baseline-subtracted RMS noise (ddof=0).

    Returns
    -------
    numpy.ndarray
        Signal-to-noise ratio at each event.
    """
    if baseline is None or rms is None:
        baseline, rms = calculate_baseline_and_rms(
            np.asarray(tof_high), np.asarray(hs_time)
        )
    tof_max = np.max(tof_high, axis=1) - np.asarray(baseline)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(tof_max / np.asarray(rms))


def analyze_peaks(
    tof_high: xr.DataArray,
    high_sampling_time: xr.DataArray,
    mass_scale: xr.DataArray,
    event_num: int,
    peaks_2d: np.ndarray,
) -> tuple[NDArray, NDArray, NDArray, NDArray]:
    """
    Fit an EMG curve to the Time of Flight data around each peak.

    Parameters
    ----------
    tof_high : xarray.DataArray
        The time of flight array.
    high_sampling_time : xarray.DataArray
        The high sampling time array.
    mass_scale : xarray.DataArray
        Time to mass scale.
    event_num : int
        Dust event number (for debugging purposes).
    peaks_2d : numpy.ndarray
        Nested list of peak indices.

    Returns
    -------
    params: numpy.ndarray
        Array of the EMG fit parameters (mu, sigma, lambda) at the corresponding mass.
        Empty mass slots contain zeros.

    area_under_emg : numpy.ndarray
        Array of the area under the EMG curve at that mass. Empty mass slots
        contain zeros.
    """
    # Initialize arrays to store EMG fit results
    # fit_params: (500, 3) array where the first dimension is the estimated ion mass (
    # 0-499)
    # and the second is EMG fit parameters (mu, sigma, lambda) for peaks at that mass
    # area_under_emg: (500) array storing the area under each EMG peak at
    # corresponding mass.
    ion_mass_dim = 500
    fit_params = np.zeros((ion_mass_dim, 3))
    area_under_emg = np.zeros(ion_mass_dim)
    chisqrs = np.zeros(ion_mass_dim)
    redchis = np.zeros(ion_mass_dim)
    for peak in peaks_2d[event_num]:
        # Take a slice of 5 samples on either side of the peak
        start = max(0, peak - 5)
        end = min(len(tof_high), peak + 6)

        time_slice = high_sampling_time[start:end]
        tof_slice = tof_high[start:end]

        param, chisqr, redchi = fit_emg(time_slice, tof_slice, event_num)
        if np.all(np.isnan(param)):
            continue

        area = calculate_area_under_emg(time_slice, param)
        # extract the variables
        k, mu, sigma = param
        # Calculate lambda
        lam = 1 / (k * sigma)
        # Find the index where time is closest to mu
        time_idx = np.argmin(np.abs(high_sampling_time.data - mu))
        mass = mass_scale[time_idx]
        # Round calculated mass to get the index
        # If that index is already taken, keep increasing the index by one
        # until we find an empty slot.
        # This ensures we don't overwrite existing data when we have multiple peaks
        # close to the same mass number
        if mass < 0:
            logger.warning(f"Warning: Calculated a negative mass: {mass}.")

        mass = max(0, round(mass))
        # Find the first index with non-zero fit parameters, starting from current mass
        non_zero_idxs = np.nonzero(np.all(fit_params[mass:] != 0, axis=-1))[0]
        # Determine index to use
        # If no non-zero parameters found, use current mass index
        # Otherwise, use the current mass plus offset to first non-zero index
        idx = mass if not non_zero_idxs.size else mass + non_zero_idxs[0]

        if idx < 500:
            fit_params[idx] = np.array([mu, sigma, lam])
            area_under_emg[idx] = area
            chisqrs[idx] = chisqr
            redchis[idx] = redchi
        else:
            logger.warning(f"Unable to find a slot for mass: {mass}. Discarding value.")

    return fit_params, area_under_emg, chisqrs, redchis


def fit_emg(
    peak_time: np.ndarray, peak_signal: np.ndarray, event_num: int
) -> tuple[NDArray, float, float]:
    """
    Fit an exponentially modified gaussian function to the peak signal.

    Scipy.stats.exponnorm.pdf uses parameters shape (k),
    location (mu), and scale (sigma) where k = 1/(sigma*lambda)
    with lambda being the exponential decay rate.

    Parameters
    ----------
    peak_time : numpy.ndarray
        TOF high +5 and -5 samples around peak.
    peak_signal : numpy.ndarray
        High sampling time array at +5 and -5 samples around peak.
    event_num : int
        Dust event number (for debugging purposes).

    Returns
    -------
    param : numpy.ndarray
        Fitted EMG optimal values for the parameters (popt) [k (shape parameter), mu,
        sigma] if fit is successful, array of np.nans otherwise.
    chisqr : float
        Chi-square value if fit is successful, np.nan otherwise.
    redchi : float
        Reduced chi-square value if fit is successful, np.nan otherwise.
    """
    # Initial Guess for the parameters of the emg fit:
    # center of gaussian
    mu = peak_time[np.argmax(peak_signal)]
    sigma = np.std(peak_time) / 10
    # Decay rate
    lam = 1 / (peak_time[-1] - peak_time[0])
    # Calculate shape parameter K from lambda and sigma
    k = 1 / (lam * sigma)
    p0 = [k, mu, sigma]

    try:
        param, _ = curve_fit(
            exponnorm.pdf, peak_time, peak_signal, p0=p0, maxfev=100_000
        )

    except RuntimeError as e:
        logger.warning(
            f"Failed to fit EMG curve: {e}\n"
            f"Time range: {peak_time[0]:.2f} to {peak_time[-1]:.2f}\n"
            f"Signal range: {min(peak_signal):.2f} to {max(peak_signal):.2f}\n"
            f"Event number: {event_num}\n"
            "Returning np.nan values."
        )
        return np.full(len(p0), np.nan), np.nan, np.nan

    emg_fit = exponnorm.pdf(peak_time, *param)
    chisqr, redchi = chi_square(peak_signal, emg_fit, len(p0))

    return param, chisqr, redchi


def calculate_area_under_emg(time_slice: np.ndarray, param: np.ndarray) -> float:
    """
    Calculate the area under the emg fit which is equal to the impact charge.

    Parameters
    ----------
    time_slice : numpy.ndarray
        Time values around the peak.
    param : numpy.ndarray
        Optimal parameters (k, mu, sigma) for the emg curve fit.

    Returns
    -------
    float
        Total area under the emg curve.
    """
    # Extract EMG fit parameters: k, mu, sigma
    k, mu, sigma = param
    # Compute integral
    area, _ = quad(exponnorm.pdf, time_slice[0], time_slice[-1], args=(k, mu, sigma))

    return float(area)


def estimate_dust_mass(
    low_sampling_time: xr.DataArray,
    target_signal: xr.DataArray,
    remove_noise: bool = False,
    waveform_name: str = "",
    saturation_flag: int = 0,
    baseline_mean: float | None = None,
) -> tuple[NDArray, float, float, float, NDArray, float]:
    """
    Filter and fit the target or ion grid signals to get the total dust impact charge.

    Fit only when a sample after the first 3 microseconds exceeds 4 times the
    baseline RMS noise. Target excursions must be positive; Ion Grid excursions
    may have either polarity. Skipped fits return NaN products.

    Parameters
    ----------
    low_sampling_time : xarray.DataArray
        The low sampling time array in microseconds.
    target_signal : xarray.DataArray
        Target signal data.
    remove_noise : bool
        If true, attempt to remove background noise, otherwise fit on the unfiltered
        signal.
    waveform_name : str
        Channel name used to select channel-specific fit bounds.
    saturation_flag : int
        Waveform saturation flag from L1b. A value of 1 skips fitting and returns
        NaN fit parameters, charge, chi-square values, fitted samples, and peak time.
    baseline_mean : float or None
        L1b mean baseline used to initialize the fit. Calculated from the first
        3 microseconds when omitted in standalone calls.

    Returns
    -------
    param : numpy.ndarray
        Optimal target signal fit values for the parameters (popt)
        [time_of_impact, constant_offset, amplitude, rise_time, discharge_time]
        if fit successful. None otherwise.
    sig_amp : float
        Absolute difference between the analytic pulse extremum and fitted
        baseline, in pC. NaN if the fit is unavailable.
    chi_squared : float
        Sum of squared residuals from the fit.
    reduced_chi_squared : float
        Chi-squared per degree of freedom.
    result : numpy.ndarray
        The model values evaluated at each time point.
    impact_charge_time : float
        Analytic pulse extremum time in microseconds relative to the waveform
        trigger. NaN if the fit is unavailable.
    """
    signal = np.array(target_signal.data)
    time = np.array(low_sampling_time.data)
    null_result = (
        np.full(5, np.nan),
        np.nan,
        np.nan,
        np.nan,
        np.full(time.shape, np.nan),
        np.nan,
    )
    if saturation_flag == 1:
        return null_result
    if baseline_mean is None:
        baseline, _ = calculate_baseline_and_rms(signal, time)
        baseline_mean = float(baseline)
    if remove_noise:
        logger.debug(
            "estimate_dust_mass fits the raw low-rate waveform directly; "
            "remove_noise is ignored for this fit path."
        )
    channel_name = waveform_name or str(getattr(target_signal, "name", ""))

    # Initial Guess for the parameters of the ion grid signal
    time_of_impact = 0.0  # Time of dust hit
    constant_offset = baseline_mean
    signal_relative_to_baseline = np.asarray(signal - baseline_mean, dtype=float)
    if np.any(np.isfinite(signal_relative_to_baseline)):
        amplitude = float(
            signal_relative_to_baseline[
                np.nanargmax(np.abs(signal_relative_to_baseline))
            ]
        )
    else:
        amplitude = float("nan")
    if channel_name != "Ion_Grid" and (not np.isfinite(amplitude) or amplitude <= 0.0):
        amplitude = float(np.max(signal) - baseline_mean)
    if not np.isfinite(amplitude) or (channel_name != "Ion_Grid" and amplitude <= 0.0):
        amplitude = float(np.max(signal))

    rise_time_0 = 0.371  # How fast the signal rises (us)
    discharge_time_0 = 37.1  # How fast signal decays (us)

    p0 = [time_of_impact, constant_offset, amplitude, rise_time_0, discharge_time_0]
    positive_min = float(np.finfo(float).eps)
    amplitude_lower_bound: float = positive_min
    amplitude_upper_bound: float = float(np.inf)
    if channel_name == "Ion_Grid":
        if np.isfinite(amplitude) and amplitude < 0.0:
            amplitude_lower_bound = float(-np.inf)
            amplitude_upper_bound = -positive_min
        else:
            amplitude_lower_bound = positive_min
            amplitude_upper_bound = float(np.inf)
    bounds = (
        [-np.inf, -np.inf, amplitude_lower_bound, positive_min, positive_min],
        [np.inf, np.inf, amplitude_upper_bound, np.inf, np.inf],
    )

    if not _has_low_rate_signal(time, signal, channel_name):
        return null_result

    try:
        with np.errstate(invalid="ignore", over="ignore"):
            param, _ = curve_fit(
                fit_impact,
                time,
                signal,
                p0=p0,
                bounds=bounds,
                maxfev=100_000,  # , epsfcn=1e-10
            )
    except RuntimeError as e:
        logger.warning(
            f"Failed to fit curve: {e}\n"
            f"Time range: {time[0]:.2f} to {time[-1]:.2f}\n"
            f"Signal range: {min(signal):.2f} to {max(signal):.2f}\n"
            "Returning None."
        )
        return null_result

    impact_fit = fit_impact(time, *param)
    # Evaluate the analytic extremum rather than the nearest waveform sample.
    t_max = param[0] + param[3] * np.log((param[4] / param[3]) + 1.0)
    y_max = float(fit_impact(np.asarray([t_max], dtype=float), *param)[0])
    sig_amp = abs(float(y_max - param[1]))
    chisqr, redchi = chi_square(signal, impact_fit, len(p0))

    return param, float(sig_amp), chisqr, redchi, impact_fit, float(t_max)


def fit_impact(
    time: np.ndarray,
    time_of_impact: float,
    constant_offset: float,
    amplitude: float,
    rise_time: float,
    discharge_time: float,
) -> NDArray:
    """
    Fit function for the Ion Grid and two target signals.

    Parameters
    ----------
    time : np.ndarray
        Time values for the signal (us).
    time_of_impact : float
        Time of dust impact (us).
    constant_offset : float
        Initial baseline noise.
    amplitude : float
        Signal height (pC).
    rise_time : float
        How fast the signal rises (s).
    discharge_time : float
        How fast the signal decays (s).

    Returns
    -------
    np.ndarray
        Function values calculated at the input time points.

    Notes
    -----
    Impact charge fit function [1]_:
    Y(t) = C₀ + H(t - t₀)[C₂(1 - e^(-(t-t₀)/τ₁))e^(-(t-t₀)/τ₂) - C₁]

    References
    ----------
    .. [1] Horányi, M., et al. (2014), The Lunar Dust Experiment (LDEX) Onboard the
       Lunar Atmosphere and Dust Environment Explorer (LADEE) mission, Space Sci. Rev.,
       185(1–4), 93–113, doi:10.1007/s11214-014-0118-7.
    """
    time_since_impact = time - time_of_impact
    elapsed_time = np.maximum(time_since_impact, 0.0)

    exponent_1 = 1.0 - np.exp(-elapsed_time / rise_time)
    exponent_2 = np.exp(-elapsed_time / discharge_time)

    return constant_offset + np.heaviside(time_since_impact, 0) * (
        amplitude * exponent_1 * exponent_2
    )


def _has_low_rate_signal(time: NDArray, signal: NDArray, channel_name: str) -> bool:
    """
    Check for a sample above 4 times the baseline RMS noise.

    Parameters
    ----------
    time : numpy.ndarray
        Sample times in microseconds.
    signal : numpy.ndarray
        Target or Ion Grid waveform in engineering units.
    channel_name : str
        Waveform name. Ion Grid permits either polarity; targets require a
        positive excursion from the baseline.

    Returns
    -------
    bool
        Whether a finite sample after the first 3 microseconds exceeds the
        threshold. False when no finite baseline samples are available.
    """
    noise_mean, noise_rms = calculate_baseline_and_rms(signal, time)
    if not (np.isfinite(noise_mean) and np.isfinite(noise_rms)):
        return False

    # Only finite samples outside the shared statistics' first 3 microseconds
    # can establish the presence of a pulse.
    finite_time = np.isfinite(time)
    window_start = float(np.min(time[finite_time]))
    signal_window = finite_time & (time >= window_start + 3.0) & np.isfinite(signal)
    excursions = signal[signal_window] - noise_mean
    if channel_name == "Ion_Grid":
        excursions = np.abs(excursions)
    return bool(np.any(excursions > 4.0 * noise_rms))


def remove_signal_noise(
    time: np.ndarray, signal: np.ndarray, good_mask: np.ndarray
) -> NDArray:
    """
    Remove linear, sine wave, and high frequency background noise from the input signal.

    Parameters
    ----------
    time : np.ndarray
        Time values for the signal.
    signal : numpy.ndarray
        Target or Ion Grid signal.
    good_mask : numpy.ndarray
        Boolean mask for the signal array to determine where the baseline noise is.

    Returns
    -------
    numpy.ndarray
        Signal with linear, sine wave, and high frequency background noise filtered out.
    """
    # Remove linear noise
    signal = detrend(signal, type="linear")
    # Remove sine wave Background
    baseline_detrended = signal[good_mask]
    # Approximate initial values for the fit
    amplitude: float = max(baseline_detrended)
    frequency = idex_constants.TARGET_NOISE_FREQUENCY
    # Horizontal wave shift
    phase_shift = 45
    # Minimize function
    p0 = [amplitude, frequency, phase_shift]
    # Fit a sign wave to the baseline noise with initial best guesses of
    # amplitude, period, and phase shift
    try:
        # Set epsfcn to 1e-10 to mimic what lmfit minimize does
        param, _ = curve_fit(
            sine_fit,
            time[good_mask],
            baseline_detrended,
            p0=p0,
            maxfev=100_000,
            epsfcn=1e-10,
        )
        # Remove the sine wave background from the signal
        signal -= sine_fit(time, *param)
    except RuntimeError as e:
        logger.warning(f"Failed to fit background noise sine wave : {e}\n")

    # Use the butterworth filter to smooth remaining noise and remove noise above
    # desired cutoff
    signal = butter_lowpass_filter(time, signal)
    return signal


def sine_fit(time: np.ndarray, a: float, f: float, p: float) -> NDArray:
    """
    Generate a sine wave with given amplitude, angular frequency, and phase.

    Parameters
    ----------
    time : numpy.ndarray
        Time points at which to evaluate the sine wave, in seconds.
    a : float
        Amplitude of the sine wave.
    f : float
        Angular frequency of the sine wave.
    p : float
        Phase shift of the sine wave in radians.

    Returns
    -------
    numpy.ndarray
        Sine wave values calculated at the input time points.
    """
    return a * np.sin(f * time + p)


def butter_lowpass_filter(
    time: np.ndarray,
    signal: np.ndarray,
    cutoff: float = idex_constants.TARGET_HIGH_FREQUENCY_CUTOFF,
) -> NDArray:
    """
    Apply a Butterworth low-pass filter to remove high frequency noise from the signal.

    Parameters
    ----------
    time : numpy.ndarray
        Time values for the signal.
    signal : numpy.ndarray
        Target or Ion Grid signal.
    cutoff : float
        Frequency cutoff in Mhz (time is in microseconds).

    Returns
    -------
    numpy.ndarray
        Filtered signal.
    """
    sample_period = time[1] - time[0]
    # sampling frequency
    fs = (time[-1] - time[0]) / sample_period  # Hz
    # Calculate nyquist frequency
    # It is the highest frequency for the sampling frequency
    nyq = 0.5 * fs
    # sine wave can be approx represented as quadratic
    order = 2
    # Normalize the nyquist frequency. It is expected to be between 0 and 1
    normal_cutoff = cutoff / nyq
    # Get the filter coefficients
    b, a = butter(order, normal_cutoff, btype="low", analog=False)
    y = filtfilt(b, a, signal)
    return y


def chi_square(
    observed: np.ndarray, expected: np.ndarray, num_params: int
) -> tuple[float, float]:
    """
    Calculate the chi-square and reduced chi-square statistics.

    This implementation follows the approach used in lmfit.minimize()'s
    _calculate_statistics() method, which calculates chi-square as the sum of squared
    residuals:

        chisqr = (residual**2).sum()

    And reduced chi-square as the chi-square divided by degrees of freedom:

        ndata = len(residual)
        nfree = ndata - number_of_parameters
        redchi = chisqr / max(1, nfree)

    Parameters
    ----------
    observed : numpy.ndarray
       The observed signal.
    expected : numpy.ndarray
       The expected signal calculated with the fit parameters.
    num_params : int
       The number of parameters used in the fit.

    Returns
    -------
    chisqr : float
        The chi-square value.
    redchi : float
        The reduced chi-square value.
    """
    residuals = observed - expected
    chisqr = float(np.sum(residuals**2))
    redchi = chisqr / max(1, (len(observed) - num_params))
    return chisqr, redchi
