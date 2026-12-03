import numpy as np
import pandas as pd
import pytest
import xarray as xr

from imap_processing import imap_module_directory
from imap_processing.ialirt.l0 import process_swapi
from imap_processing.ialirt.l0.process_swapi import (
    _complete_coarse_sweeps,
    _fit_chunk,
    _inertial_to_swapi,
    _voltages_for_table,
    process_swapi_ialirt,
)
from imap_processing.spice.time import et_to_ttj2000ns, str_to_et
from imap_processing.swapi.constants import (
    NOMINAL_K_FACTOR,
    SWEEP_CADENCE_SECONDS,
    Species,
)
from imap_processing.swapi.fitting.common import OneMinuteChunk
from imap_processing.swapi.forward_model.maxwellian.builder import (
    maxwellian_model,
)
from imap_processing.swapi.forward_model.response.deadtime import deadtime_factor
from imap_processing.swapi.forward_model.response.measurement_times import (
    sweep_measurement_times,
)
from imap_processing.swapi.l2.swapi_l2 import SWAPI_LIVETIME
from imap_processing.swapi.swapi_utils import read_swapi_lut_table
from imap_processing.utils import packet_file_to_datasets


@pytest.fixture(scope="session")
def esa_unit_conversion_table() -> pd.DataFrame:
    esa_file_path = (
        imap_module_directory
        / "tests/swapi/lut/imap_swapi_esa-unit-conversion_20251210_v002.csv"
    )
    df = read_swapi_lut_table(esa_file_path)
    return df


@pytest.mark.parametrize(
    "table_id, expected_first, expected_last",
    [
        # Sweep 0 has two timestamps (2/11/2025 and 5/19/2025); the latest
        # one (622.52 ... 51.81) should be used, not the older (619 ... 57).
        (0, [622.52, 622.52], [56.5, 51.81]),
        (1, [2994.5, 2994.5], [56.5, 51.81]),
        # This is the one used in flight
        (2, [10240.0, 9389.94292], [56.5, 51.81]),
    ],
)
def test_voltages_for_table(
    esa_unit_conversion_table, table_id, expected_first, expected_last
):
    """Test that voltages_for_table() returns the absolute value of the 62
    coarse ESA step voltages from the most recent LUT entry for the sweep
    table."""
    voltages = _voltages_for_table(esa_unit_conversion_table, table_id)

    assert voltages.shape == (62,)
    assert voltages.dtype == np.float64
    assert np.all(voltages > 0)
    np.testing.assert_allclose(voltages[:2], expected_first)
    np.testing.assert_allclose(voltages[-2:], expected_last)


def test_voltages_for_table_unknown_sweep(esa_unit_conversion_table):
    """Test that voltages_for_table() raises for a sweep not in the LUT."""
    with pytest.raises(ValueError, match="No esa unit conversion available"):
        _voltages_for_table(esa_unit_conversion_table, 99)


@pytest.fixture
def sample_unpacked_data(sc_packet_path, furnish_kernels):
    """Flight I-ALiRT packets from 2026-03-31 (25 consecutive complete sweeps)."""
    _, xtce_path = sc_packet_path
    packet_files = sorted(
        (imap_module_directory / "tests/ialirt/data/l0").glob(
            "iois_1_packets_2026_090_*"
        )
    )
    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        return xr.concat(
            [
                packet_file_to_datasets(f, xtce_path, use_derived_value=False)[478]
                for f in packet_files
            ],
            dim="epoch",
        )


@pytest.mark.external_test_data
def test_complete_coarse_sweeps_peak_matches_l2(
    sample_unpacked_data, esa_unit_conversion_table
):
    # TODO rewrite this
    """Spot check complete_sweeps() on flight I-ALiRT packets: the peak voltage and
    peak count rate of a sweep match the SWAPI L2 sweep with the same start time."""
    sweep_start_met = 512629392
    l2_peak_energy = 1038.004216
    l2_peak_count_rate = 10379.311

    sweeps = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert sweeps is not None
    assert sweeps["count_rate"].shape == (25, 62)
    np.testing.assert_array_equal(
        sweeps["esa_energy"].values,
        np.broadcast_to(
            _voltages_for_table(esa_unit_conversion_table, 4),
            sweeps["esa_energy"].shape,
        ),
    )

    sweep = sweeps.isel(sweep=sweeps["sweep_start_met"].values == sweep_start_met)
    assert sweep.sizes["sweep"] == 1
    sweep = sweep.isel(sweep=0)

    peak = np.argmax(sweep["count_rate"].values)
    peak_voltage = sweep["esa_energy"].values[peak]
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
    # TODO rewrite this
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
    # TODO rewrite this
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


@pytest.mark.external_test_data
def test_complete_coarse_sweeps_large_counts(
    sample_unpacked_data, esa_unit_conversion_table, monkeypatch
):
    """Test that uint16 counts above 4095 don't overflow when decompressed."""
    baseline = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert baseline is not None
    n_sweeps = baseline.sizes["sweep"]

    monkeypatch.setattr(
        process_swapi,
        "process_sweep_data",
        lambda *a, **k: np.full((n_sweeps, 72), 4370, dtype=np.uint16),
    )
    sweeps = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert sweeps is not None
    np.testing.assert_allclose(sweeps["count_rate"].values, 4370 * 16 / SWAPI_LIVETIME)


@pytest.mark.external_test_data
def test_process_swapi_ialirt(
    sample_unpacked_data, esa_unit_conversion_table, furnish_kernels, swapi_calibration
):
    """Test process_swapi_ialirt() on flight I-ALiRT packets: one record per
    window of 5 consecutive sweeps, with the header on the spacecraft clock and
    swapi_epoch on SWAPI's clock."""
    with furnish_kernels(["naif0012.tls", "imap_sclk_0036.tsc"]):
        swapi_data = process_swapi_ialirt(
            sample_unpacked_data,
            calibration_lut_table=esa_unit_conversion_table,
            calibration=swapi_calibration,
        )

    # TODO figure out how to deal with None here...
    sweeps = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert sweeps is not None
    n_sweeps = sweeps.sizes["sweep"]

    assert len(swapi_data) == n_sweeps - 4

    # TODO add assertions on content


@pytest.mark.external_test_data
def test_process_swapi_ialirt_needs_5_consecutive_sweeps(
    sample_unpacked_data, esa_unit_conversion_table, swapi_calibration
):
    """Test that process_swapi_ialirt() returns no records when there is no run
    of 5 consecutive sweeps."""
    acq = sample_unpacked_data["swapi_acq"].values
    baseline = _complete_coarse_sweeps(sample_unpacked_data, esa_unit_conversion_table)
    assert baseline is not None
    all_starts = baseline["sweep_start_met"].values

    # keep only the first 4 complete sweeps.
    four_sweeps = sample_unpacked_data.isel(epoch=acq < all_starts[4])
    sweeps = _complete_coarse_sweeps(four_sweeps, esa_unit_conversion_table)
    assert sweeps is not None
    assert sweeps.sizes["sweep"] == 4
    assert (
        process_swapi_ialirt(
            four_sweeps,
            calibration_lut_table=esa_unit_conversion_table,
            calibration=swapi_calibration,
        )
        == []
    )

    # drop one packet from every 5th sweep, leaving runs of 4.
    dropped_starts = all_starts[4::5]
    gapped = sample_unpacked_data.isel(epoch=~np.isin(acq, dropped_starts + 5))
    assert (
        process_swapi_ialirt(
            gapped,
            calibration_lut_table=esa_unit_conversion_table,
            calibration=swapi_calibration,
        )
        == []
    )


SPIN = "fit_single_maxwellian_with_spin"
DUAL = "fit_dual_maxwellian_no_spin"


@pytest.mark.parametrize(
    ("params", "expected_calls"),
    [
        pytest.param(
            {
                "velocity": [0.0, -400.0, 0.0],
                "density": 5.0,
                "temperature": 80_000.0,
            },
            [SPIN],
            id="on_axis",
        ),
        pytest.param(
            {
                "velocity": [15.0, -450.0, -15.0],
                "density": 5.0,
                "temperature": 100_000.0,
            },
            [SPIN],
            id="deflected",
        ),
        pytest.param(
            {
                "velocity": [0.0, -400.0, 0.0],
                "density": 5.0,
                "temperature": 200_000.0,
                "suprathermal": (0.25, 3e6),
            },
            [DUAL],
            id="shocked",
        ),
        pytest.param(
            {
                "velocity": [0.0, -350.0, 0.0],
                "density": 5.0,
                "temperature": 300_000.0,
                "suprathermal": (2.0, 1.2e6),
            },
            [DUAL],
            id="shocked_blended",
        ),
    ],
)
def test_fit_chunk(
    swapi_calibration,
    monkeypatch,
    params,
    expected_calls,
):

    epoch = int(et_to_ttj2000ns(str_to_et("2026-01-01T00:00:00")))
    cadence_ns = int(SWEEP_CADENCE_SECONDS * 1e9)
    esa_voltages = np.geomspace(100, 20_000, 62)[::-1] / NOMINAL_K_FACTOR
    # (sweep, esa_step) like the count rates
    chunk_voltages = np.tile(esa_voltages, (5, 1))
    sweep_start_epochs = [epoch + i * cadence_ns for i in range(5)]
    epochs = np.array(
        [sweep_measurement_times(start)[1:63] for start in sweep_start_epochs]
    )
    inertial_to_swapi = _inertial_to_swapi(
        epochs.ravel(), reference_epoch=sweep_start_epochs[0], spin_period=14.889
    ).reshape(*epochs.shape, 3, 3)
    chunk_model = maxwellian_model(
        esa_voltages=chunk_voltages.ravel(),
        epochs=epochs.ravel(),
        inertial_to_swapi=inertial_to_swapi.reshape(-1, 3, 3),
        species=Species.PROTON,
        calibration=swapi_calibration,
    )
    velocity = np.asarray(params["velocity"])
    populations = [(params["density"], params["temperature"])] + (
        [params["suprathermal"]] if "suprathermal" in params else []
    )
    ideal = sum(chunk_model(n, t, velocity)[0] for n, t in populations).reshape(
        5, esa_voltages.size
    )
    observable = ideal * deadtime_factor(ideal)

    # TODO is there a cleaner way to do this?
    calls = []
    for name in [DUAL, SPIN]:
        original = getattr(process_swapi, name)
        monkeypatch.setattr(
            process_swapi,
            name,
            lambda *a, _f=original, _n=name, **k: calls.append(_n) or _f(*a, **k),
        )

    fit_speed, fit_density, fit_temperature = _fit_chunk(
        OneMinuteChunk(
            count_rates=observable,
            esa_voltages=chunk_voltages,
            epochs=epochs,
            inertial_to_swapi=inertial_to_swapi,
        ),
        calibration=swapi_calibration,
    )

    assert calls == expected_calls
    assert fit_speed == pytest.approx(np.linalg.norm(velocity), rel=0.01)
    assert fit_density == pytest.approx(params["density"], rel=0.05)
    assert fit_temperature == pytest.approx(params["temperature"], rel=0.05)
