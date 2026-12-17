"""Functions to support I-ALiRT SWAPI processing."""

from __future__ import annotations

import logging
from decimal import Decimal

import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from scipy.spatial.transform import Rotation

from imap_processing.constants import NOMINAL_SPIN_PERIOD_SEC, SPIN_PERIOD_CONVERSION
from imap_processing.ialirt.utils.constants import (
    SWAPI_NO_MACRO,
    SWAPI_STATUS_BITS_START_DATE,
)
from imap_processing.ialirt.utils.grouping import (
    _populate_instrument_header_items,
    find_groups,
)
from imap_processing.ialirt.utils.time import calculate_time
from imap_processing.quality_flags import SWAPIIALiRTFlags
from imap_processing.spice.time import met_to_datetime64, met_to_ttj2000ns, met_to_utc
from imap_processing.swapi.constants import (
    NUM_ENERGY_STEPS,
    SWAPI_LIVETIME,
    SWEEP_CADENCE_SECONDS,
    Species,
)
from imap_processing.swapi.fitting.common import OneMinuteChunk
from imap_processing.swapi.fitting.dual_maxwellian import fit_dual_maxwellian_no_spin
from imap_processing.swapi.fitting.single_maxwellian import (
    fit_single_maxwellian_no_spin,
    fit_single_maxwellian_with_spin,
)
from imap_processing.swapi.forward_model.response.calibration import (
    SwapiResponseCalibration,
)
from imap_processing.swapi.forward_model.response.measurement_species_response import (
    passband_center_speed,
)
from imap_processing.swapi.forward_model.response.measurement_times import (
    sweep_measurement_times,
)
from imap_processing.swapi.l1.swapi_l1 import process_sweep_data

logger = logging.getLogger(__name__)

# no-spin fit temperature [K] above which the dual fit is attempted
DUAL_FIT_TEMPERATURE_THRESHOLD_K = 3e5
# minimum fit R^2 for a fit's moments to be reported
MIN_R_SQUARED = 0.9


def process_swapi_ialirt(
    unpacked_data: xr.Dataset,
    *,
    calibration_lut_table: pd.DataFrame,
    response_calibration: SwapiResponseCalibration,
) -> list[dict]:
    """
    Extract I-ALiRT variables and calculate coincidence count rate.

    Parameters
    ----------
    unpacked_data : xr.Dataset
        SWAPI I-ALiRT data that has been parsed from the spacecraft packet.
    calibration_lut_table : pd.DataFrame
        DataFrame containing the contents of the SWAPI esa-unit-conversion lookup table.
    response_calibration : SwapiResponseCalibration
        Instrument calibration data.

    Returns
    -------
    swapi_data : list[dict]
        A list of dictionaries, each dictionary containing all of the data variables for
        the SWAPI I-ALiRT product.
    """
    logger.info("Processing SWAPI.")

    sweeps: xr.Dataset | None = _complete_coarse_sweeps(
        unpacked_data, calibration_lut_table
    )

    if sweeps is None:
        logger.info("no complete sweeps could be parsed, returning empty list")
        return []

    swapi_data: list[dict] = []

    for i in range(sweeps.sizes["sweep"] - OneMinuteChunk.N_SWEEPS + 1):
        chunk = sweeps.isel(sweep=slice(i, i + OneMinuteChunk.N_SWEEPS))

        # skip if the sweeps are not consecutive
        if not np.allclose(
            np.diff(chunk["sweep_start_met"].values),
            SWEEP_CADENCE_SECONDS,
            atol=0.05,
        ):
            continue

        # center of chunk time
        swapi_met = np.mean(chunk["sweep_start_met"].values) + SWEEP_CADENCE_SECONDS / 2
        swapi_epoch = int(met_to_ttj2000ns(swapi_met))

        # note that although the fine steps differ from sweep to sweep,
        # this variable holds only the 62 coarse steps
        esa_voltages = chunk["esa_voltage"].values
        if not np.all(esa_voltages == esa_voltages[0]):
            logger.warning(
                "Skipping chunk centered at MET %.3f (%s):"
                " differing ESA voltages across sweeps.",
                swapi_met,
                met_to_utc(swapi_met),
            )
            continue

        # spin_period is NaN for any sweep with no valid spin period packets
        spin_periods = chunk["spin_period"].dropna("sweep")
        if spin_periods.size == 0:
            spin_period = NOMINAL_SPIN_PERIOD_SEC
            logger.warning(
                "Chunk centered at MET %.3f (%s): no valid spin period,"
                " falling back to nominal %.1f s.",
                swapi_met,
                met_to_utc(swapi_met),
                spin_period,
            )
        else:
            spin_period = spin_periods.median().item()

        sweep_start_epochs = met_to_ttj2000ns(chunk["sweep_start_met"].values).tolist()

        # (sweep, esa_step)
        epochs = np.array(
            [sweep_measurement_times(start)[1:63] for start in sweep_start_epochs]
        )

        fit_input = OneMinuteChunk(
            count_rates=chunk["count_rate"].values,
            esa_voltages=esa_voltages,
            epochs=epochs,
            inertial_to_swapi=_inertial_to_swapi(
                epochs.ravel(),
                reference_epoch=sweep_start_epochs[0],
                spin_period=spin_period,
            ).reshape(*epochs.shape, 3, 3),
        )

        try:
            speed, density, temperature = _fit_chunk(
                fit_input, calibration=response_calibration
            )
        except Exception:
            logger.warning(
                "Chunk centered at MET %.3f (%s): exception during fit;"
                " reporting fill values.",
                swapi_met,
                met_to_utc(swapi_met),
                exc_info=True,
            )
            speed, density, temperature = np.nan, np.nan, np.nan

        # always report the speed, using the peak if it would otherwise be a fill value
        if not np.isfinite(speed):
            speed = _peak_speed(fit_input)

        # TODO document the lag between this and the SWAPI epoch
        sc_met = np.array(
            [
                chunk["sweep_start_sc_met"].values[0],
                chunk["sweep_end_sc_met"].values[-1],
            ]
        )

        swapi_data.append(
            _populate_instrument_header_items(sc_met)
            | {
                "instrument": "swapi",
                "swapi_epoch": swapi_epoch,
                "swapi_pseudo_proton_speed": _to_decimal(speed),
                "swapi_pseudo_proton_density": _to_decimal(density),
                "swapi_pseudo_proton_temperature": _to_decimal(temperature),
                # quality_flags has dims (sweep=5, packet=12); OR all of them
                # so the record is flagged if any packet in the 60 s is flagged
                "swapi_quality_flags": int(
                    np.bitwise_or.reduce(chunk["quality_flags"].values, axis=None)
                ),
            }
        )

    return swapi_data


def _to_decimal(value: float) -> Decimal | None:
    """
    Convert a fit result to a Decimal for the backend database software.

    The backend requires Decimals with finite values, or None if there is a gap.
    The fitting code reports NaN if the fit fails, which isn't compatible with the
    backend.

    Parameters
    ----------
    value : float
        The value to convert.

    Returns
    -------
    decimal : Decimal or None
        The Decimal object.
    """
    if not np.isfinite(value):
        return None
    return Decimal(f"{value:.3f}")


def _complete_coarse_sweeps(
    unpacked_data: xr.Dataset, calibration_lut_table: pd.DataFrame
) -> xr.Dataset | None:
    """
    Extract per-sweep data from raw I-ALiRT data (coarse steps only).

    Parameters
    ----------
    unpacked_data : xr.Dataset
        SWAPI I-ALiRT data that has been parsed from the spacecraft packet.
    calibration_lut_table : pd.DataFrame
        DataFrame containing the contents of the SWAPI esa-unit-conversion lookup table.

    Returns
    -------
    sweeps : xr.Dataset or None
        All complete sweeps, sorted by time, with 62 coarse ESA steps.
        None if there are no complete sweeps.
        - Data vars
            * count_rate (sweep, esa_step=62) [ct/s]
            * esa_voltage (sweep, esa_step=62) [V]
            * spin_period (sweep) [s]
            * quality_flags (sweep, packet=12): SWAPIIALiRTFlags
        - Coords
            * sweep_start_met (sweep): SWAPI acquisition time of the first
              packet of the sweep, MET [s]
            * sweep_start_sc_met (sweep): spacecraft time of the first packet
              of the sweep, MET [s]
            * sweep_end_sc_met (sweep): spacecraft time of the last packet
              of the sweep, MET [s]
    """
    sci_dataset = unpacked_data.sortby("epoch", ascending=True)

    # add met to sci_dataset since it's needed by find_groups
    sci_dataset["met"] = calculate_time(
        sci_dataset["sc_sclk_sec"], sci_dataset["sc_sclk_sub_sec"], 256
    )

    grouped_dataset = find_groups(sci_dataset, (0, 11), "swapi_seq_number", "met")

    if grouped_dataset.group.size == 0:
        logger.warning(
            "There was an issue with the SWAPI grouping process, returning None."
        )
        return None

    complete_groups = []
    incomplete_groups = []
    for group, sweep in grouped_dataset.groupby("group"):
        # Sequence values for the group. Should be 0-11 with no duplicates.
        seq_values = sweep["swapi_seq_number"].values.astype(int)

        # Complete if all sequence numbers 0-11 are present, in order, with no
        # duplicates. Otherwise, the sweep is incomplete.
        if np.array_equal(seq_values, np.arange(12)):
            complete_groups.append(int(group))
        else:
            incomplete_groups.append(int(group))

    if incomplete_groups:
        logger.info(
            f"The following swapi groups were skipped due to "
            f"missing or duplicate pkt_counter values: "
            f"{incomplete_groups}"
        )

    if not complete_groups:
        return None

    is_complete_packet = grouped_dataset["group"].isin(complete_groups)
    complete_sweep_packets = grouped_dataset.isel(epoch=is_complete_packet)

    # process_sweep_data reorders all complete sweeps at once -> (n_sweeps, 72).
    compressed_counts = np.asarray(
        process_sweep_data(complete_sweep_packets, "swapi_coin_cnt")
    )
    # cast to float first so counts above 4095 don't overflow the
    # packet's uint16 type when decompressed.
    decompressed_counts = compressed_counts.astype(np.float64) * 16
    count_rates = decompressed_counts[:, 1:63] / SWAPI_LIVETIME

    # Take one packet per sweep (the first one, seq no. 0);
    # assume that the metadata is the same for all of them
    first_packets = complete_sweep_packets.isel(
        epoch=complete_sweep_packets["swapi_seq_number"] == 0
    )
    last_packets = complete_sweep_packets.isel(
        epoch=complete_sweep_packets["swapi_seq_number"] == 11
    )
    table_ids = first_packets["swapi_version"].values.astype(int)
    sweep_start_met_times = first_packets["swapi_acq"].values.astype(float)
    sweep_start_times = np.atleast_1d(met_to_datetime64(sweep_start_met_times))
    esa_voltages = np.stack(
        [
            _voltages_for_table(calibration_lut_table, table_id, sweep_time)
            for table_id, sweep_time in zip(table_ids, sweep_start_times, strict=True)
        ]
    )

    spin_periods = (
        (complete_sweep_packets.sc_spin_period * SPIN_PERIOD_CONVERSION)
        # keep valid only
        .where(complete_sweep_packets.sc_spinperiodvalid)
        # take median of valid per sweep (group)
        .groupby("group")
        .median()
        # keep valid sweeps (groups) only
        .sel(group=complete_groups)
        .data
    )

    # one flag per packet, reshaped to (sweep, packet=12)
    packet_flags = _packet_quality_flags(complete_sweep_packets)
    quality_flags = packet_flags.reshape(len(sweep_start_met_times), -1)

    return xr.Dataset(
        data_vars={
            "count_rate": (["sweep", "esa_step"], count_rates, {"units": "ct/s"}),
            "esa_voltage": (["sweep", "esa_step"], esa_voltages, {"units": "V"}),
            "spin_period": ("sweep", spin_periods, {"units": "s"}),
            "quality_flags": (["sweep", "packet"], quality_flags),
        },
        coords={
            "sweep_start_met": ("sweep", sweep_start_met_times),
            "sweep_start_sc_met": ("sweep", first_packets["met"].values),
            "sweep_end_sc_met": ("sweep", last_packets["met"].values),
        },
    )


def _packet_quality_flags(packets: xr.Dataset) -> npt.NDArray[np.uint8]:
    """
    Set quality flags for each packet from its status bits.

    swapi_flag: flagged if 1 (invalid).
    swapi_pcem_rate_mitigation_st: flagged if 1 (active).
    swapi_scem_rate_mitigation_st: flagged if 1 (active).
    swapi_macro_running: flagged if not 7 (a macro is running).

    Parameters
    ----------
    packets : xr.Dataset
        SWAPI I-ALiRT packets.

    Returns
    -------
    quality_flags : numpy.ndarray of uint8
        Bitwise SWAPIIALiRTFlags for each packet.
    """
    # 1 = INVALID, as defined in ialirt.xml.
    invalid = packets["swapi_flag"].values == 1
    # the other status bits were added by the 2026-07-15 FSW update
    acq_times = met_to_datetime64(packets["swapi_acq"].values.astype(float))
    after_update = acq_times >= SWAPI_STATUS_BITS_START_DATE
    pcem_active = after_update & (packets["swapi_pcem_rate_mitigation_st"].values == 1)
    scem_active = after_update & (packets["swapi_scem_rate_mitigation_st"].values == 1)
    macro_running = after_update & (
        packets["swapi_macro_running"].values != SWAPI_NO_MACRO
    )

    quality_flags = np.zeros(packets.sizes["epoch"], dtype=np.uint8)
    quality_flags[invalid] |= SWAPIIALiRTFlags.INVALID.value
    quality_flags[pcem_active] |= SWAPIIALiRTFlags.PCEM_RATE_MITIGATION.value
    quality_flags[scem_active] |= SWAPIIALiRTFlags.SCEM_RATE_MITIGATION.value
    quality_flags[macro_running] |= SWAPIIALiRTFlags.MACRO_RUNNING.value
    return quality_flags


def _voltages_for_table(
    calibration_lut_table: pd.DataFrame,
    table_id: int,
    sweep_time: np.datetime64,
) -> np.ndarray:
    """
    Look up the coarse ESA voltages for a sweep table at a given time.

    Uses the latest entry with matching table ID where (timestamp <= ``sweep_time``).

    Parameters
    ----------
    calibration_lut_table : pd.DataFrame
        SWAPI esa-unit-conversion lookup table.
    table_id : int
        ID of the ESA voltage sweep table. The packet refers to this as
        ``swapi_version``. The table refers to it as "Sweep #".
    sweep_time : np.datetime64
        Start time of the sweep.

    Returns
    -------
    esa_voltages : np.ndarray
        Absolute value ESA voltage [V] for the 62 coarse steps.
    """
    timestamps = pd.to_datetime(
        calibration_lut_table["timestamp"], format="%m/%d/%Y %H:%M"
    )
    is_table = calibration_lut_table["Sweep #"] == table_id
    in_effect = timestamps[is_table & (timestamps <= pd.Timestamp(sweep_time))]
    if in_effect.empty:
        raise ValueError(
            f"No entry available for sweep table {table_id} at {sweep_time}."
        )
    entry_time = in_effect.max()
    subset = calibration_lut_table[is_table & (timestamps == entry_time)]
    subset = subset.sort_values("ESA Step #")
    steps = subset["ESA Step #"].to_numpy()
    if not np.array_equal(steps, np.arange(NUM_ENERGY_STEPS)):
        raise ValueError(
            f"Sweep table {table_id} entry at {entry_time} should have ESA steps "
            f"0-{NUM_ENERGY_STEPS - 1}; got {steps.tolist()}."
        )
    esa_voltages: np.ndarray = np.abs(subset["Voltage"].to_numpy()[1:63].astype(float))
    return esa_voltages


def _inertial_to_swapi(
    epochs: npt.NDArray[np.int64],
    *,
    reference_epoch: int,
    spin_period: float,
) -> npt.NDArray[np.float64]:
    """
    Compute realistic rotations from an inertial frame to the SWAPI frame.

    The coordinate system is somewhat arbitrary, this just needs to mimic the spin
    of the spacecraft enough to allow the forward model to get the density right.

    Parameters
    ----------
    epochs : numpy.ndarray of int64, shape (n,)
        Times of the rotations in TT J2000 ns.
    reference_epoch : int
        Time at which the inertial frame is the SWAPI frame in TT J2000 ns.
    spin_period : float
        The spin period of the spacecraft in seconds.

    Returns
    -------
    numpy.ndarray of float64, shape (n, 3, 3)
        Rotation matrices taking inertial vectors to SWAPI vectors.
    """
    # TODO use more meaningful rotation matrices in the future
    #   based on e.g. the MAG I-ALiRT code. that could potentially allow us
    #   to report flow angles. for now, this approximation has minimal effect
    #   on speed/density/temperature, which is all that I-ALiRT reports currently.
    spin_phase_degrees = 360 * ((epochs - reference_epoch) / 1e9) / spin_period
    rotations: npt.NDArray[np.float64] = Rotation.from_euler(
        "y",
        -spin_phase_degrees.reshape(-1, 1),
        degrees=True,
    ).as_matrix()
    return rotations.reshape(-1, 3, 3)


def _fit_chunk(
    chunk: OneMinuteChunk,
    *,
    calibration: SwapiResponseCalibration,
) -> tuple[float, float, float]:
    """
    Fit solar wind moments for a single chunk.

    Parameters
    ----------
    chunk : OneMinuteChunk
        The measurements to fit.
    calibration : SwapiResponseCalibration
        Instrument calibration data.

    Returns
    -------
    pseudo_moments : tuple[float, float, float]
        Pseudo proton speed [km/s], density [cm^-3] and temperature [K]. If the
        fit fails, all are NaN.
    """
    no_spin_fit = fit_single_maxwellian_no_spin(chunk, calibration=calibration)
    if no_spin_fit is None:
        return np.nan, np.nan, np.nan

    if (
        np.isfinite(no_spin_fit.temperature)
        and no_spin_fit.temperature > DUAL_FIT_TEMPERATURE_THRESHOLD_K
    ):
        dual_fit = fit_dual_maxwellian_no_spin(chunk, calibration=calibration)
        if (
            dual_fit is not None
            and np.isfinite(dual_fit.r_squared)
            and dual_fit.r_squared >= MIN_R_SQUARED
            and dual_fit.core_density > no_spin_fit.density
        ):
            # I-ALiRT reports only the core population
            return dual_fit.speed, dual_fit.core_density, dual_fit.core_temperature
    else:
        spin_fit = fit_single_maxwellian_with_spin(
            chunk, calibration=calibration, seed=no_spin_fit
        )
        if (
            spin_fit is not None
            and np.isfinite(spin_fit.r_squared)
            and spin_fit.r_squared >= MIN_R_SQUARED
        ):
            # I-ALiRT reports only the bulk speed, not the velocity vector
            speed = float(np.linalg.norm(spin_fit.velocity))
            return speed, spin_fit.density, spin_fit.temperature

    return np.nan, np.nan, np.nan


def _peak_speed(chunk: OneMinuteChunk) -> float:
    """
    Compute the peak speed for a given chunk.

    Uses quadratic interpolation in (ln speed, ln rate) around the sweep-mean peak
    step (clamped so there's a 3-point peak window).

    For more on using quadratic interpolation to infer a peak, see "Quadratic
    Interpolation of Spectral Peaks" in Smith, Julius O., *Spectral Audio Signal
    Processing*, W3K Publishing, http://books.w3k.org/, ISBN 978-0-9745607-3-1.
    Online: https://ccrma.stanford.edu/~jos/sasp/Quadratic_Interpolation_Spectral_Peaks.html.

    Parameters
    ----------
    chunk : OneMinuteChunk
        The measurements.

    Returns
    -------
    peak_speed : float
        The peak speed [km/s], or NaN if the rates have no peak.
    """
    sweep_mean_rates = np.nan_to_num(chunk.count_rates.mean(axis=0), nan=0.0)
    speeds = passband_center_speed(chunk.esa_voltages.mean(axis=0), Species.PROTON)
    peak_step = int(np.argmax(sweep_mean_rates))
    center = int(np.clip(peak_step, 1, len(speeds) - 2))
    neighborhood = slice(center - 1, center + 2)
    u = np.log(speeds[neighborhood])

    # rates are floored at 1 count/s so that empty steps have a finite log
    a, b, _ = np.polyfit(u, np.log(np.maximum(sweep_mean_rates[neighborhood], 1.0)), 2)
    # evaluate the quadratic peak
    u_peak = -b / (2 * a)
    # clamp to lie within the 3 points, just in case
    u_peak = np.clip(u_peak, u.min(), u.max())
    return float(np.exp(u_peak))
