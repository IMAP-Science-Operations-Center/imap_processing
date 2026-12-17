import itertools
from decimal import Decimal
from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from imap_processing import imap_module_directory
from imap_processing.constants import NOMINAL_SPIN_PERIOD_SEC
from imap_processing.ialirt.l0 import process_swapi
from imap_processing.ialirt.l0.process_swapi import (
    _complete_coarse_sweeps,
    _fit_chunk,
    _packet_quality_flags,
    _peak_speed,
    _to_decimal,
    _voltages_for_table,
    process_swapi_ialirt,
)
from imap_processing.quality_flags import SWAPIIALiRTFlags
from imap_processing.swapi.constants import SWAPI_LIVETIME, Species
from imap_processing.swapi.fitting.common import OneMinuteChunk
from imap_processing.swapi.fitting.dual_maxwellian import DualNoSpinMaxwellianFit
from imap_processing.swapi.fitting.single_maxwellian import (
    SingleNoSpinMaxwellianFit,
    SingleSpinMaxwellianFit,
)
from imap_processing.swapi.forward_model.response.measurement_species_response import (
    passband_center_speed,
)
from imap_processing.swapi.swapi_utils import read_swapi_lut_table
from imap_processing.utils import packet_file_to_datasets


@pytest.fixture(scope="session")
def xtce_swapi_path():
    """Returns the xtce auxiliary directory."""
    return imap_module_directory / "ialirt" / "packet_definitions" / "ialirt_swapi.xml"


@pytest.fixture(scope="session")
def binary_packet_path():
    """Returns the binary packet path."""
    return (
        imap_module_directory
        / "tests"
        / "ialirt"
        / "data"
        / "l0"
        / "BinLog CCSDS_FRAG_TLM_20240826_152323Z_IALIRT_data_for_SDC.bin"
    )


@pytest.fixture(scope="session")
def esa_unit_conversion_table(_download_test_data) -> pd.DataFrame:
    """
    Read the ESA unit conversion table.

    Returns
    -------
    esa_unit_conversion_table : pandas.DataFrame
        The ESA unit conversion table.
    """
    esa_file_path = (
        imap_module_directory
        / "tests/swapi/lut/imap_swapi_esa-unit-conversion_20251210_v002.csv"
    )
    df = read_swapi_lut_table(esa_file_path)
    return df


@pytest.fixture(scope="session")
def swapi_test_data():
    """Returns the l0 validation dataframe."""
    data_path = (
        imap_module_directory
        / "tests"
        / "ialirt"
        / "data"
        / "l0"
        / "eu_SWP_IAL_20240826_152033.csv"
    )
    data = pd.read_csv(data_path)

    return data


@pytest.fixture
def xarray_data(binary_packet_path, xtce_swapi_path):
    """Create SWAPI xarray dataset for testing."""

    xarray_data = packet_file_to_datasets(
        binary_packet_path, xtce_swapi_path, use_derived_value=True
    )[1187]
    return xarray_data


@pytest.fixture
def sample_unpacked_data(sc_packet_path, furnish_kernels):
    """Flight I-ALiRT packets from 2026-03-31 (25 consecutive complete sweeps)."""
    _, xtce_path = sc_packet_path
    packet_files = sorted(
        (imap_module_directory / "tests/ialirt/data/l0").glob(
            "iois_1_packets_2026_090_*"
        )
    )
    # yield inside the with block so that the kernels stay loaded during the test
    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        yield xr.concat(
            [
                packet_file_to_datasets(f, xtce_path, use_derived_value=False)[478]
                for f in packet_files
            ],
            dim="epoch",
        )


def test_decom_packets(xarray_data, swapi_test_data):
    """Check that all instrument parameters are accounted for after decom."""

    # TODO: confirm w/ SWAPI team validity_enum flag can be
    #  consistent with other instruments.
    fields_to_test = {
        "swapi_flag": "I_ALIRT_STATUS",
        "swapi_reserved": "INST_RES_ST",
        "swapi_seq_number": "SEQ_NUMBER",
        "swapi_version": "SWEEP_TABLE",
        "swapi_coin_cnt0": "COIN_CNT0",
        "swapi_coin_cnt1": "COIN_CNT1",
        "swapi_coin_cnt2": "COIN_CNT2",
        "swapi_coin_cnt3": "COIN_CNT3",
        "swapi_coin_cnt4": "COIN_CNT4",
        "swapi_coin_cnt5": "COIN_CNT5",
        "swapi_spare": "SPARE",
        "swapi_shcoarse": "SHCOARSE",
    }
    _, index, test_index = np.intersect1d(
        xarray_data["swapi_acq"], swapi_test_data["ACQ_TIME"], return_indices=True
    )

    for xarray_field, test_field in fields_to_test.items():
        actual_values = xarray_data[xarray_field].values[index]
        expected_values = swapi_test_data[test_field].values[test_index]

        # Assert that all values match
        assert np.all(actual_values == expected_values), (
            f"Mismatch found in {xarray_field}: "
            f"actual {actual_values}, expected {expected_values}"
        )


@pytest.mark.external_test_data
@pytest.mark.parametrize(
    ("moments", "expected"),
    [
        ((400.0, 5.0, 1e5), [Decimal("400.000"), Decimal("5.000"), Decimal("1e5")]),
        # a failed fit must be None, not a NaN Decimal (DynamoDB rejects it)
        # except the speed, which falls back to the peak speed
        ((np.nan, np.nan, np.nan), [Decimal("350.000"), None, None]),
        # a non-finite fit speed alone is replaced by the peak speed
        ((np.inf, 5.0, 1e5), [Decimal("350.000"), Decimal("5.000"), Decimal("1e5")]),
        # an exception in one fit must not abort the remaining windows
        # the peak speed is still reported when the fit raises
        (RuntimeError("fit failed"), [Decimal("350.000"), None, None]),
    ],
)
@mock.patch("imap_processing.ialirt.l0.process_swapi._fit_chunk")
@mock.patch("imap_processing.ialirt.l0.process_swapi._peak_speed", return_value=350.0)
def test_process_swapi_ialirt(
    mock_peak_speed,
    mock_fit_chunk,
    sample_unpacked_data,
    esa_unit_conversion_table,
    furnish_kernels,
    moments,
    expected,
):
    """Test process_swapi_ialirt() on flight I-ALiRT packets: one record per
    window of 5 consecutive sweeps, carrying the fit results."""
    # note: an iterable side_effect raises exception items
    mock_fit_chunk.side_effect = itertools.repeat(moments)

    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        swapi_result = process_swapi_ialirt(
            sample_unpacked_data,
            calibration_lut_table=esa_unit_conversion_table,
            response_calibration=mock.sentinel.calibration,
        )

    # 25 consecutive sweeps -> 21 five-sweep windows
    assert len(swapi_result) == 21
    for record in swapi_result:
        assert [
            record["swapi_pseudo_proton_speed"],
            record["swapi_pseudo_proton_density"],
            record["swapi_pseudo_proton_temperature"],
        ] == expected
        # These packets are from 2026-03-31, before the 2026-07-15 FSW update,
        # when swapi_macro_running reads 0 (not NO_MACRO = 7). The macro bit is
        # ignored before the update, so nothing is flagged.
        assert record["swapi_quality_flags"] == SWAPIIALiRTFlags.NONE


@pytest.mark.external_test_data
@mock.patch(
    "imap_processing.ialirt.l0.process_swapi._fit_chunk",
    return_value=(400.0, 5.0, 60000.0),
)
def test_process_swapi_ialirt_quality_flags(
    mock_fit_chunk,
    sample_unpacked_data,
    esa_unit_conversion_table,
    furnish_kernels,
):
    """Test that a status bit in one packet flags every window with that sweep."""
    acq = sample_unpacked_data["swapi_acq"].values
    first_start = acq.min()
    modified = sample_unpacked_data.copy(deep=True)
    # one packet in the second sweep
    modified["swapi_flag"].values[acq == first_start + 12 + 5] = 1

    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        swapi_result = process_swapi_ialirt(
            modified,
            calibration_lut_table=esa_unit_conversion_table,
            response_calibration=mock.sentinel.calibration,
        )

    flags = [record["swapi_quality_flags"] for record in swapi_result]
    # the second sweep is in the first two 5-sweep windows only
    assert flags[:2] == [SWAPIIALiRTFlags.INVALID] * 2
    assert flags[2:] == [SWAPIIALiRTFlags.NONE] * (len(flags) - 2)


@pytest.mark.external_test_data
@mock.patch(
    "imap_processing.ialirt.l0.process_swapi._fit_chunk",
    return_value=(400.0, 5.0, 60000.0),
)
@mock.patch(
    "imap_processing.ialirt.l0.process_swapi._inertial_to_swapi",
    wraps=process_swapi._inertial_to_swapi,
)
def test_process_swapi_ialirt_no_valid_spin_period(
    spy_inertial_to_swapi,
    mock_fit_chunk,
    sample_unpacked_data,
    esa_unit_conversion_table,
    furnish_kernels,
):
    """Test that the nominal spin period is used when none are valid."""
    modified = sample_unpacked_data.copy(deep=True)
    modified["sc_spinperiodvalid"].values[:] = 0

    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        process_swapi_ialirt(
            modified,
            calibration_lut_table=esa_unit_conversion_table,
            response_calibration=mock.sentinel.calibration,
        )

    # windows are processed with the nominal spin period, not skipped
    assert spy_inertial_to_swapi.called
    for call in spy_inertial_to_swapi.call_args_list:
        assert call.kwargs["spin_period"] == NOMINAL_SPIN_PERIOD_SEC


@pytest.mark.external_test_data
@mock.patch(
    "imap_processing.ialirt.l0.process_swapi._fit_chunk",
    return_value=(400.0, 5.0, 60000.0),
)
@mock.patch("imap_processing.ialirt.l0.process_swapi.process_sweep_data")
def test_process_swapi_ialirt_large_counts(
    mock_process_sweep_data,
    mock_fit_chunk,
    sample_unpacked_data,
    esa_unit_conversion_table,
    furnish_kernels,
):
    """Test that uint16 counts above 4095 don't overflow when decompressed."""
    mock_process_sweep_data.return_value = np.full((25, 72), 4370, dtype=np.uint16)

    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        process_swapi_ialirt(
            sample_unpacked_data,
            calibration_lut_table=esa_unit_conversion_table,
            response_calibration=mock.sentinel.calibration,
        )

    count_rates = mock_fit_chunk.call_args[0][0].count_rates
    np.testing.assert_allclose(count_rates, 4370 * 16 / SWAPI_LIVETIME)


@pytest.mark.external_test_data
@pytest.mark.parametrize(
    "table_id, expected_first, expected_last, sweep_time",
    [
        # Sweep 0 has two timestamps (2/11/2025 and 5/19/2025); the latest
        # one (622.52 ... 51.81) should be used, not the older (619 ... 57).
        (0, [622.52, 622.52], [56.5, 51.81], np.datetime64("2026-03-31")),
        # a sweep from between those dates uses the 2/11/2025 entry
        (0, [619.0, 619.0], [64.0, 57.0], np.datetime64("2025-03-01")),
        (1, [2994.5, 2994.5], [56.5, 51.81], np.datetime64("2026-03-31")),
        # This is the one used in flight
        (2, [10240.0, 9389.94292], [56.5, 51.81], np.datetime64("2026-03-31")),
    ],
)
def test_voltages_for_table(
    esa_unit_conversion_table, table_id, expected_first, expected_last, sweep_time
):
    """Test that voltages_for_table() returns the absolute value of the 62
    coarse ESA step voltages from the LUT entry in effect at the sweep time."""
    voltages = _voltages_for_table(esa_unit_conversion_table, table_id, sweep_time)

    assert voltages.shape == (62,)
    assert voltages.dtype == np.float64
    assert np.all(voltages > 0)
    np.testing.assert_allclose(voltages[:2], expected_first)
    np.testing.assert_allclose(voltages[-2:], expected_last)


@pytest.mark.external_test_data
def test_voltages_for_table_unknown_sweep(esa_unit_conversion_table):
    """Test that voltages_for_table() raises when no LUT entry is in effect."""
    with pytest.raises(ValueError, match="No entry available"):
        _voltages_for_table(esa_unit_conversion_table, 99, np.datetime64("2026-03-31"))
    # table 0's first entry is from 2/11/2025
    with pytest.raises(ValueError, match="No entry available"):
        _voltages_for_table(esa_unit_conversion_table, 0, np.datetime64("2024-01-01"))


@pytest.mark.external_test_data
def test_voltages_for_table_wrong_steps(esa_unit_conversion_table):
    """Test that voltages_for_table() raises if the selected LUT entry does not
    have each of the 72 ESA steps exactly once."""
    entry = esa_unit_conversion_table[esa_unit_conversion_table["Sweep #"] == 4]
    time = np.datetime64("2026-03-31")
    voltages = _voltages_for_table(entry, 4, time)
    assert voltages.shape == (62,)

    # row order doesn't matter, since the function sorts by step
    np.testing.assert_array_equal(_voltages_for_table(entry[::-1], 4, time), voltages)

    missing_step = entry.drop(entry.index[-1])
    duplicate_step = pd.concat([entry, entry.iloc[[5]]])
    for broken in (missing_step, duplicate_step):
        with pytest.raises(ValueError, match="should have ESA steps 0-71"):
            _voltages_for_table(broken, 4, time)


@pytest.mark.external_test_data
def test_complete_coarse_sweeps_peak_matches_l2(
    sample_unpacked_data, esa_unit_conversion_table
):
    """Spot check complete_sweeps() on flight I-ALiRT packets: the peak voltage and
    peak count rate of a sweep match the SWAPI L2 sweep with the same start time."""
    sweep_start_met = 512629392
    l2_peak_energy = 1038.004216
    l2_peak_count_rate = 10379.311

    sweeps = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert sweeps is not None
    assert sweeps["count_rate"].shape == (25, 62)
    np.testing.assert_array_equal(
        sweeps["esa_voltage"].values,
        np.broadcast_to(
            _voltages_for_table(
                esa_unit_conversion_table, 4, np.datetime64("2026-03-31")
            ),
            sweeps["esa_voltage"].shape,
        ),
    )

    sweep = sweeps.isel(sweep=sweeps["sweep_start_met"].values == sweep_start_met)
    assert sweep.sizes["sweep"] == 1
    sweep = sweep.isel(sweep=0)

    peak = np.argmax(sweep["count_rate"].values)
    peak_voltage = sweep["esa_voltage"].values[peak]
    # L2 esa_energy [eV/q] = voltage * K factor (1.93 in the LUT).
    np.testing.assert_allclose(peak_voltage, l2_peak_energy / 1.93, rtol=1e-3)

    # I-ALiRT counts are compressed by 16 (truncated), so the peak rate
    # is the L2 rate rounded down to a multiple of 16 counts.
    peak_count_rate = sweep["count_rate"].values[peak]
    l2_peak_counts = round(l2_peak_count_rate * SWAPI_LIVETIME)
    np.testing.assert_allclose(
        peak_count_rate, (l2_peak_counts // 16 * 16) / SWAPI_LIVETIME, rtol=1e-9
    )


@pytest.mark.external_test_data
def test_complete_coarse_sweeps_spin_period(
    sample_unpacked_data, esa_unit_conversion_table
):
    """Test the per-sweep spin period parsing behavior."""
    # the spin period is all ~14.889 s here
    sweeps = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert sweeps is not None
    np.testing.assert_allclose(sweeps["spin_period"].values, 14.889, rtol=1e-4)

    # if there are no valid values for the sweep, NaN spin period for just that sweep
    acq = sample_unpacked_data["swapi_acq"].values
    first_start = sweeps["sweep_start_met"].values[0]
    modified = sample_unpacked_data.copy(deep=True)
    in_first_sweep = (acq >= first_start) & (acq < first_start + 12)
    modified["sc_spinperiodvalid"].values[in_first_sweep] = 0
    sweeps = _complete_coarse_sweeps(modified, esa_unit_conversion_table)
    assert sweeps is not None
    assert np.isnan(sweeps["spin_period"].values[0])
    assert np.all(np.isfinite(sweeps["spin_period"].values[1:]))


@pytest.mark.external_test_data
def test_complete_coarse_sweeps_drops_incomplete(
    sample_unpacked_data, esa_unit_conversion_table
):
    """Test that complete_sweeps() drops a sweep with a missing or duplicated
    packet, keeps the others, and returns None when no sweep is complete."""
    acq = sample_unpacked_data["swapi_acq"].values
    baseline = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert baseline is not None
    all_starts = baseline["sweep_start_met"].values

    # drop the 6th packet (seq 5) of the second sweep.
    dropped_start = all_starts[1]
    missing = sample_unpacked_data.isel(epoch=acq != dropped_start + 5)
    sweeps = _complete_coarse_sweeps(missing, esa_unit_conversion_table)
    assert sweeps is not None
    expected = all_starts[all_starts != dropped_start]
    np.testing.assert_array_equal(sweeps["sweep_start_met"].values, expected)

    # repeat the 6th packet of the third sweep.
    repeated_start = all_starts[2]
    i_repeat = int(np.flatnonzero(acq == repeated_start + 5)[0])
    with_duplicate = xr.concat(
        [sample_unpacked_data, sample_unpacked_data.isel(epoch=[i_repeat])],
        dim="epoch",
    ).sortby("epoch")
    sweeps = _complete_coarse_sweeps(with_duplicate, esa_unit_conversion_table)
    assert sweeps is not None
    expected = all_starts[all_starts != repeated_start]
    np.testing.assert_array_equal(sweeps["sweep_start_met"].values, expected)

    # less than 12s of data -> no full sweeps
    assert (
        _complete_coarse_sweeps(
            sample_unpacked_data.isel(epoch=slice(0, 11)), esa_unit_conversion_table
        )
        is None
    )


# 2026-03-31, before the 2026-07-15 FSW update filled in MACRO_RUNNING
MET_BEFORE_UPDATE = 512629392
# ~2026-11-06, after the FSW update
MET_AFTER_UPDATE = MET_BEFORE_UPDATE + 220 * 86400


def _status_packets(met, n_packets=3):
    """Packets with all status bits clear (NO_MACRO)."""
    return xr.Dataset(
        {
            "swapi_acq": ("epoch", np.full(n_packets, met, np.uint32)),
            "swapi_flag": ("epoch", np.zeros(n_packets, np.uint8)),
            "swapi_pcem_rate_mitigation_st": ("epoch", np.zeros(n_packets, np.uint8)),
            "swapi_scem_rate_mitigation_st": ("epoch", np.zeros(n_packets, np.uint8)),
            "swapi_macro_running": ("epoch", np.full(n_packets, 7, np.uint8)),
        }
    )


@pytest.mark.parametrize(
    ("field", "value", "met", "expected"),
    [
        # nominal: all clear
        ("swapi_flag", 0, MET_AFTER_UPDATE, SWAPIIALiRTFlags.NONE),
        ("swapi_flag", 1, MET_AFTER_UPDATE, SWAPIIALiRTFlags.INVALID),
        (
            "swapi_pcem_rate_mitigation_st",
            1,
            MET_AFTER_UPDATE,
            SWAPIIALiRTFlags.PCEM_RATE_MITIGATION,
        ),
        (
            "swapi_scem_rate_mitigation_st",
            1,
            MET_AFTER_UPDATE,
            SWAPIIALiRTFlags.SCEM_RATE_MITIGATION,
        ),
        # any macro other than NO_MACRO (7), e.g. GAIN (5)
        ("swapi_macro_running", 5, MET_AFTER_UPDATE, SWAPIIALiRTFlags.MACRO_RUNNING),
        ("swapi_macro_running", 0, MET_AFTER_UPDATE, SWAPIIALiRTFlags.MACRO_RUNNING),
        # before the FSW update, only SWAPI_FLAG is used
        ("swapi_flag", 1, MET_BEFORE_UPDATE, SWAPIIALiRTFlags.INVALID),
        ("swapi_macro_running", 0, MET_BEFORE_UPDATE, SWAPIIALiRTFlags.NONE),
        ("swapi_pcem_rate_mitigation_st", 1, MET_BEFORE_UPDATE, SWAPIIALiRTFlags.NONE),
        ("swapi_scem_rate_mitigation_st", 1, MET_BEFORE_UPDATE, SWAPIIALiRTFlags.NONE),
    ],
)
def test_packet_quality_flags(field, value, met, expected, furnish_kernels):
    """Test that each status bit flags only its own packet."""
    packets = _status_packets(met)
    packets[field].values[1] = value

    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        flags = _packet_quality_flags(packets)

    assert flags.dtype == np.uint8
    np.testing.assert_array_equal(flags, [0, expected, 0])


def test_packet_quality_flags_combined(furnish_kernels):
    """Test that several status bits in one packet are combined."""
    packets = _status_packets(MET_AFTER_UPDATE, n_packets=1)
    packets["swapi_flag"].values[0] = 1
    packets["swapi_scem_rate_mitigation_st"].values[0] = 1

    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        flags = _packet_quality_flags(packets)

    assert flags[0] == SWAPIIALiRTFlags.INVALID | SWAPIIALiRTFlags.SCEM_RATE_MITIGATION
    assert SWAPIIALiRTFlags(int(flags[0])).name == "INVALID|SCEM_RATE_MITIGATION"


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (412.34567, Decimal("412.346")),
        (np.nan, None),
        (np.inf, None),
    ],
)
def test_to_decimal(value, expected):
    """Test that _to_decimal() rounds finite values and maps non-finite to None."""
    assert _to_decimal(value) == expected


@pytest.mark.parametrize(
    ("no_spin", "spin", "dual", "expected"),
    [
        pytest.param(
            {"density": 5.0, "temperature": 1e5, "speed": 400.0, "r_squared": 0.99},
            {
                "density": 5.5,
                "temperature": 9e4,
                "velocity": [0.0, -400.0, 30.0],
                "r_squared": 0.99,
            },
            None,
            (np.hypot(400.0, 30.0), 5.5, 9e4),
            id="spin",
        ),
        pytest.param(
            {"density": 5.0, "temperature": 1e5, "speed": 400.0, "r_squared": 0.99},
            {
                "density": 5.5,
                "temperature": 9e4,
                "velocity": [0.0, -400.0, 30.0],
                "r_squared": 0.5,
            },
            None,
            (np.nan, np.nan, np.nan),
            id="spin_poor_fit",
        ),
        pytest.param(
            {"density": 5.0, "temperature": np.nan, "speed": 400.0, "r_squared": 0.99},
            {
                "density": 5.5,
                "temperature": 9e4,
                "velocity": [0.0, -400.0, 30.0],
                "r_squared": 0.99,
            },
            None,
            (np.hypot(400.0, 30.0), 5.5, 9e4),
            id="no_spin_nan_falls_back_to_spin",
        ),
        pytest.param(
            {"density": 5.0, "temperature": 5e5, "speed": 400.0, "r_squared": 0.99},
            None,
            {
                "core_density": 6.0,
                "core_temperature": 2e5,
                "suprathermal_density": 0.5,
                "suprathermal_temperature": 3e6,
                "speed": 410.0,
                "r_squared": 0.99,
            },
            (410.0, 6.0, 2e5),
            id="dual",
        ),
        pytest.param(
            {"density": 5.0, "temperature": 5e5, "speed": 400.0, "r_squared": 0.99},
            None,
            None,
            (np.nan, np.nan, np.nan),
            id="dual_failed",
        ),
        pytest.param(
            {"density": 5.0, "temperature": 5e5, "speed": 400.0, "r_squared": 0.99},
            None,
            {
                "core_density": 6.0,
                "core_temperature": 2e5,
                "suprathermal_density": 0.5,
                "suprathermal_temperature": 3e6,
                "speed": 410.0,
                "r_squared": 0.5,
            },
            (np.nan, np.nan, np.nan),
            id="dual_poor_fit",
        ),
        pytest.param(
            {"density": 5.0, "temperature": 5e5, "speed": 400.0, "r_squared": 0.99},
            None,
            {
                "core_density": 4.0,
                "core_temperature": 2e5,
                "suprathermal_density": 0.5,
                "suprathermal_temperature": 3e6,
                "speed": 410.0,
                "r_squared": 0.99,
            },
            (np.nan, np.nan, np.nan),
            id="dual_core_below_single_density",
        ),
    ],
)
def test_fit_chunk(no_spin, spin, dual, expected):
    """Test that _fit_chunk() picks the spin or dual fit based on the no-spin
    temperature, and reports NaN when the chosen fit is rejected."""
    # spin=None means the dual branch is expected (the dual fit may fail)
    no_spin_fit = SingleNoSpinMaxwellianFit(**no_spin)
    spin_fit = None if spin is None else SingleSpinMaxwellianFit(**spin)
    dual_fit = None if dual is None else DualNoSpinMaxwellianFit(**dual)

    chunk, calibration = mock.sentinel.chunk, mock.sentinel.calibration
    with (
        mock.patch.object(
            process_swapi, "fit_single_maxwellian_no_spin", return_value=no_spin_fit
        ),
        mock.patch.object(
            process_swapi, "fit_single_maxwellian_with_spin", return_value=spin_fit
        ) as mock_spin,
        mock.patch.object(
            process_swapi, "fit_dual_maxwellian_no_spin", return_value=dual_fit
        ) as mock_dual,
    ):
        result = _fit_chunk(chunk, calibration=calibration)

    np.testing.assert_allclose(result, expected)
    if spin is None:
        mock_spin.assert_not_called()
        mock_dual.assert_called_once_with(chunk, calibration=calibration)
    else:
        mock_dual.assert_not_called()
        mock_spin.assert_called_once_with(
            chunk, calibration=calibration, seed=no_spin_fit
        )


@pytest.mark.parametrize("no_spin_failed", [True, False])
def test_fit_chunk_single_fit_failed(no_spin_failed):
    """Test that _fit_chunk() reports NaN when the no-spin or spin fit fails."""
    no_spin_fit = (
        None
        if no_spin_failed
        else SingleNoSpinMaxwellianFit(
            density=5.0, temperature=1e5, speed=400.0, r_squared=0.99
        )
    )
    with (
        mock.patch.object(
            process_swapi, "fit_single_maxwellian_no_spin", return_value=no_spin_fit
        ),
        mock.patch.object(
            process_swapi, "fit_single_maxwellian_with_spin", return_value=None
        ) as mock_spin,
        mock.patch.object(process_swapi, "fit_dual_maxwellian_no_spin") as mock_dual,
    ):
        result = _fit_chunk(mock.sentinel.chunk, calibration=mock.sentinel.calibration)

    np.testing.assert_allclose(result, (np.nan, np.nan, np.nan))
    mock_dual.assert_not_called()
    assert mock_spin.called is not no_spin_failed


@pytest.mark.parametrize(
    ("step", "fraction", "amplitude"),
    [
        (30, 0.0, 1e4),
        (30, 0.3, 1e4),
        (30, 0.5, 1e4),
        (0, 0.3, 1e4),
        (30, 0.0, 0.0),
        (30, 0.0, np.nan),
    ],
)
def test_peak_speed(step, fraction, amplitude):
    """Test that _peak_speed() recovers the center of a peak that is Gaussian in
    ln speed, or returns NaN when there is no peak."""
    n_sweeps, n_steps = OneMinuteChunk.N_SWEEPS, OneMinuteChunk.N_STEPS
    esa_voltages = np.tile(np.geomspace(10000.0, 50.0, n_steps), (n_sweeps, 1))
    ln_speeds = np.log(passband_center_speed(esa_voltages[0], Species.PROTON))
    ln_center = (1 - fraction) * ln_speeds[step] + fraction * ln_speeds[step + 1]
    count_rates = amplitude * np.tile(
        np.exp(-(((ln_speeds - ln_center) / 0.1) ** 2)), (n_sweeps, 1)
    )
    count_rates[:, -1] = np.nan  # NaN rates count as zero
    chunk = OneMinuteChunk(
        count_rates=count_rates,
        esa_voltages=esa_voltages,
        epochs=np.zeros((n_sweeps, n_steps), dtype=np.int64),
        inertial_to_swapi=np.broadcast_to(np.eye(3), (n_sweeps, n_steps, 3, 3)),
    )

    expected = np.exp(ln_center) if amplitude > 0 else np.nan
    assert _peak_speed(chunk) == pytest.approx(expected, rel=1e-9, nan_ok=True)


@pytest.mark.external_test_data
def test_process_spacecraft_packet(
    esa_unit_conversion_table, swapi_postlaunch_sc_packet_path
):
    """Tests spacecraft packet processing."""

    packet_path, xtce_ialirt_path = swapi_postlaunch_sc_packet_path
    xarray_data = tuple(
        packet_file_to_datasets(packet, xtce_ialirt_path, use_derived_value=False)[478]
        for packet in packet_path
    )
    postlaunch_sc_xarray_data = xr.concat(xarray_data, dim="epoch")

    postlaunch_sc_xarray_data["swapi_version"].data = np.full_like(
        postlaunch_sc_xarray_data["swapi_version"].data, 2
    )
    swapi_product = process_swapi_ialirt(
        postlaunch_sc_xarray_data,
        calibration_lut_table=esa_unit_conversion_table,
        response_calibration=mock.sentinel.calibration,
    )

    assert len(swapi_product) == 0
