"""Test coverage for imap_processing.hi.l1b.hi_l1b.py"""

from unittest import mock

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from imap_processing.cdf.utils import load_cdf, write_cdf
from imap_processing.hi import hi_l1c
from imap_processing.hi.hi_l1a import MILLISECOND_TO_S
from imap_processing.hi.hi_l1b import (
    annotate_direct_events,
    any_good_direct_events,
    compute_coincidence_type_and_tofs,
    compute_hae_coordinates,
    compute_reference_hv_values,
    de_ccsds_qf,
    de_esa_energy_step,
    de_esa_step_met,
    de_gain_test_filter,
    de_nominal_bin_and_spin_phase,
    de_quality_flag,
    de_reassign_late_events,
    get_esa_to_esa_energy_step_lut,
    housekeeping,
)
from imap_processing.hi.utils import (
    CalibrationProductConfig,
    CoincidenceBitmap,
    EsaEnergyStepLookupTable,
    HiConstants,
)
from imap_processing.quality_flags import ImapHiL1bDeEventFlags, ImapHiL1bDeFlags
from imap_processing.spice.geometry import SpiceFrame

# Nominal detector voltage config, for use as a permissive default in tests
# that don't care about gain-test filtering.
NOMINAL_HV_VALUES = {
    "pos_defl": 6300.0,
    "neg_defl": -6300.0,
    "tof": -8000.0,
    "mcp_f": -3000.0,
    "mcp_b": -2125.0,
    "cem_f": -4500.0,
    "cem_bk_a": -2350.0,
    "cem_bk_b": -2350.0,
}


def test_hi_l1b_hk(hi_l0_test_data_path):
    """Test coverage for imap_processing.hi.hi_l1b() with
    housekeeping L1A as input"""
    bin_data_path = hi_l0_test_data_path / "H90_NHK_20241104.bin"

    l1b_datasets = housekeeping(bin_data_path)
    assert len(l1b_datasets) == 1
    assert l1b_datasets[0].attrs["Logical_source"] == "imap_hi_l1b_90sensor-hk"


@pytest.mark.external_kernel
@pytest.mark.external_test_data
@mock.patch("imap_processing.hi.hi_l1b.de_gain_test_filter")
@mock.patch("imap_processing.hi.hi_l1b.get_esa_to_esa_energy_step_lut")
def test_hi_annotate_direct_events(
    mock_get_esa_lut,
    mock_de_gain_test_filter,
    hi_l1_test_data_path,
    use_fake_spin_data_for_time,
    imap_ena_sim_metakernel,
):
    """Test coverage for imap_processing.hi_l1b.annotate_direct_events() with
    direct events L1A as input and spice kernel coverage."""
    # Mock the esa LUT object to map esa_step to the same esa_energy_step value
    mock_esa_lut = mock.MagicMock(spec=EsaEnergyStepLookupTable())
    mock_esa_lut.query.side_effect = lambda a, b: b
    mock_get_esa_lut.return_value = mock_esa_lut

    # Mock de_gain_test_filter to pass the dataset through unmodified, with
    # nominal HV delta attrs set (as it would for a matching pointing).
    def gain_test_filter_side_effect(l1b_de_ds, l1b_hk_ds):
        l1b_de_ds.attrs.update(
            CalibrationProductConfig.compute_gain_match_values(NOMINAL_HV_VALUES)
        )
        return l1b_de_ds

    mock_de_gain_test_filter.side_effect = gain_test_filter_side_effect

    # Start MET time of spin for simulated input data is 482372988
    use_fake_spin_data_for_time(482372987.999)
    l1a_test_file_path = (
        hi_l1_test_data_path / "imap_hi_l1a_45sensor-de_20250415_v999.cdf"
    )
    esa_energies_csv = (
        hi_l1_test_data_path / "imap_hi_90sensor-esa-energies_20240101_v001.csv"
    )
    # Process using test data
    l1a_dataset = load_cdf(l1a_test_file_path)
    # The simulated file's last_spin_num is a running spin count; replace it
    # with the per-ESA-step values flight data carries (two packets per step,
    # ending on spin 4 and spin 8) so each step's end can be found.
    l1a_dataset["last_spin_num"].values[:] = np.tile(
        [4, 8], l1a_dataset.sizes["epoch"] // 2
    )

    l1b_datasets = annotate_direct_events(l1a_dataset, xr.Dataset(), esa_energies_csv)
    assert len(l1b_datasets) == 1
    assert l1b_datasets[0].attrs["Logical_source"] == "imap_hi_l1b_45sensor-de"
    expected_hv_deltas = CalibrationProductConfig.compute_gain_match_values(
        NOMINAL_HV_VALUES
    )
    assert l1b_datasets[0].attrs["mcp_delta_v"] == pytest.approx(
        expected_hv_deltas["mcp_delta_v"]
    )
    assert len(l1b_datasets[0].data_vars) == 18
    # Events in the last 30 ms of their ESA step are flagged
    end_flagged = (
        l1b_datasets[0]["quality_flag"].values & ImapHiL1bDeEventFlags.END_OF_ESA_STEP
    ) != 0
    assert end_flagged.sum() == 8


@mock.patch("imap_processing.hi.hi_l1b.compute_hae_coordinates", return_value={})
@mock.patch("imap_processing.hi.hi_l1b.de_nominal_bin_and_spin_phase", return_value={})
@mock.patch(
    "imap_processing.hi.hi_l1b.compute_coincidence_type_and_tofs", return_value={}
)
@mock.patch(
    "imap_processing.hi.hi_l1b.de_gain_test_filter", side_effect=lambda ds, hk: ds
)
@mock.patch("imap_processing.hi.hi_l1b.de_esa_energy_step", return_value={})
@mock.patch("imap_processing.hi.hi_l1b.get_spin_data")
def test_annotate_direct_events_reassigns_late_events(mock_get_spin_data, *mocks):
    """Late DEs are moved after PACKET_FULL is set from the telemetered packets,
    and before the end-of-ESA-step flag is set from their corrected times."""
    # Spins of 15 s from MET 1000, so packet 0's ESA step ends at 1120, then
    # spins of 15.1 s, so packet 1's step ends at 1240.8, not 1240. A late DE
    # 119.99 s into the step is in the last 30 ms of its step only once moved.
    spin_periods = np.concatenate([np.full(8, 15.0), np.full(12, 15.1)])
    mock_get_spin_data.return_value = pd.DataFrame(
        {
            "spin_start_met": 1000.0
            + np.concatenate([[0.0], np.cumsum(spin_periods[:-1])]),
            "spin_period_sec": spin_periods,
        }
    )
    # Packet 0 is full; packet 1 starts the next ESA step and holds 2 DEs
    # from packet 0's step.
    tags = np.concatenate([_ticks(np.full(664, 70.0)), _ticks([5.0, 100.0, 119.99])])
    ccsds_index = np.array([0] * 664 + [1] * 3, dtype=np.uint16)
    esa_step_seconds = np.array([1000, 1120], dtype=np.uint32)
    n_events = len(tags)
    l1a = xr.Dataset(
        coords={
            "epoch": np.arange(2),
            "event_met": xr.DataArray(
                esa_step_seconds[ccsds_index] + tags * HiConstants.DE_CLOCK_TICK_S,
                dims=["event_met"],
            ),
        },
        data_vars={
            "ccsds_met": (["epoch"], np.array([1121, 1241], dtype=np.uint32)),
            "last_spin_num": (["epoch"], np.full(2, 8, dtype=np.uint8)),
            "src_seq_ctr": (["epoch"], np.arange(2, dtype=np.uint16)),
            "pkt_len": (["epoch"], np.zeros(2, dtype=np.uint16)),
            "spin_invalids": (["epoch"], np.zeros(2, dtype=np.uint8)),
            "esa_step_seconds": (["epoch"], esa_step_seconds),
            "esa_step_milliseconds": (["epoch"], np.zeros(2, dtype=np.uint16)),
            "de_tag": (["event_met"], tags),
            "trigger_id": xr.DataArray(
                np.ones(n_events, dtype=np.uint8),
                dims=["event_met"],
                attrs={"FILLVAL": 0},
            ),
            "tof_1": (["event_met"], np.zeros(n_events, dtype=np.uint16)),
            "tof_2": (["event_met"], np.zeros(n_events, dtype=np.uint16)),
            "tof_3": (["event_met"], np.zeros(n_events, dtype=np.uint16)),
            "ccsds_index": (["event_met"], ccsds_index),
        },
        attrs={"Logical_source": "imap_hi_l1a_90sensor-de"},
    )

    l1b = annotate_direct_events(l1a, xr.Dataset(), None)[0]

    np.testing.assert_array_equal(l1b["ccsds_index"].values, [0] * 664 + [1, 0, 0])
    np.testing.assert_allclose(
        l1b["event_met"].values[-2:], 1000 + tags[-2:] * HiConstants.DE_CLOCK_TICK_S
    )
    np.testing.assert_array_equal(
        l1b["ccsds_qf"].values, [ImapHiL1bDeFlags.PACKET_FULL, 0]
    )
    reassigned = ImapHiL1bDeEventFlags.PACKET_SHIFTED_DE
    end = ImapHiL1bDeEventFlags.END_OF_ESA_STEP
    np.testing.assert_array_equal(
        l1b["quality_flag"].values, [0] * 664 + [0, reassigned, reassigned | end]
    )


@pytest.mark.parametrize(
    "trigger_id_data, fillval, expected_result",
    [([0], 0, False), ([15, 15], 15, False), ([1], 0, True), ([1, 2, 3], 65536, True)],
)
def test_any_good_direct_events(trigger_id_data, fillval, expected_result):
    """Test coverage for any_good_direct_events()"""
    ds = xr.Dataset(
        data_vars={
            "trigger_id": xr.DataArray(
                trigger_id_data, name="trigger_id", attrs={"FILLVAL": fillval}
            )
        }
    )
    assert any_good_direct_events(ds) == expected_result


@pytest.mark.external_test_data
@mock.patch(
    "imap_processing.spice.spin.get_spacecraft_to_instrument_spin_phase_offset",
    return_value=0,
)
@mock.patch("imap_processing.hi.hi_l1b.instrument_pointing")
def test_annotate_direct_events_with_hk(
    mock_instrument_pointing,
    mock_inst_phase_offset,
    hi_l1_test_data_path,
    use_fake_spin_data_for_time,
):
    """Test imap_processing.hi_l1b.annotate_direct_events() with a
    coincident de and hk dataset but mocked spice."""
    # Mock instrument pointing to return zeros since we don't have spice kernels
    # for this time.
    mock_instrument_pointing.side_effect = lambda et, frame_a, frame_b: np.zeros(
        (len(et), 3)
    )

    l1a_de_file_path = (
        hi_l1_test_data_path / "imap_hi_l1a_90sensor-de_20241105-repoint00099_v001.cdf"
    )
    l1b_hk_file_path = (
        hi_l1_test_data_path / "imap_hi_l1b_90sensor-hk_20241105-repoint00099_v001.cdf"
    )
    esa_energies_csv = (
        hi_l1_test_data_path / "imap_hi_90sensor-esa-energies_20240101_v001.csv"
    )
    # Process using test data
    l1a_dataset = load_cdf(l1a_de_file_path)
    hk_dataset = load_cdf(l1b_hk_file_path)
    # Cross-cal data used a 15 second spin period. Calculate start time of first
    # spin
    spin_start_met = (
        l1a_dataset["esa_step_seconds"].data[0].astype(float)
        + l1a_dataset["esa_step_milliseconds"].data[0].astype(float) / 1000
    )
    use_fake_spin_data_for_time(spin_start_met)

    l1b_datasets = annotate_direct_events(l1a_dataset, hk_dataset, esa_energies_csv)
    assert len(l1b_datasets) == 1
    assert l1b_datasets[0].attrs["Logical_source"] == "imap_hi_l1b_90sensor-de"
    assert len(l1b_datasets[0].data_vars) == 18
    # Verify new L1B variables exist
    assert "esa_step_met" in l1b_datasets[0].data_vars
    assert "ccsds_qf" in l1b_datasets[0].data_vars
    # Packet 1 is this file's only packet with time tags both below 30 s and
    # above 90 s; its DEs above 90 s move to packet 0. Both packets share an
    # ESA step, so event_met is unchanged.
    tag_s = l1a_dataset["de_tag"].values * HiConstants.DE_CLOCK_TICK_S
    moved = (l1a_dataset["ccsds_index"].values == 1) & (tag_s > 90)
    assert moved.sum() == 12
    expected_index = l1a_dataset["ccsds_index"].values.copy()
    expected_index[moved] = 0
    np.testing.assert_array_equal(l1b_datasets[0]["ccsds_index"].values, expected_index)
    np.testing.assert_array_equal(
        l1b_datasets[0]["event_met"].values, l1a_dataset["event_met"].values
    )

    # Events with a time tag in the ESA flyback are flagged FLYBACK and the
    # moved events PACKET_SHIFTED_DE, and only those
    flyback_mask = l1a_dataset["de_tag"].values < HiConstants.N_FLYBACK_TICKS
    assert flyback_mask.sum() > 0
    np.testing.assert_array_equal(
        l1b_datasets[0]["quality_flag"].values,
        np.where(
            flyback_mask,
            ImapHiL1bDeEventFlags.FLYBACK,
            ImapHiL1bDeEventFlags.NONE,
        )
        | np.where(
            moved,
            ImapHiL1bDeEventFlags.PACKET_SHIFTED_DE,
            ImapHiL1bDeEventFlags.NONE,
        ),
    )
    write_cdf(l1b_datasets[0])


@pytest.fixture
def synthetic_trigger_id_and_tof_data():
    """Create synthetic minimum dataset for testing the
    coincidence_type_and_time_deltas algorithm."""
    # The following coincidence type table shows possible values to consider
    # Value| # Exp | Requirements to get this value
    # -----|-------|-------------------------------
    #   0  |   0   | Non-event not recorded
    #   1  |   0   | Can't trigger c2 only
    #   2  |   1   | trigger_id = 3, tof_3 invalid
    #   3  |   1   | trigger_id = 3, tof_3 valid
    #   4  |   1   | trigger_id = 2, no valid tofs
    #   5  |   0   | B and C2 not possible?
    #   6  |   2   | trigger_id = 2 OR 3, tof_2 valid
    #   7  |   2   | trigger_id = 2 OR 3, tof_2/3 valid
    #   8  |   1   | trigger_id = 3, no valid tofs
    #   9  |   0   | A and C2 not possible?
    #  10  |   2   | trigger_id = 1, tof_2 OR trigger_id = 3, tof_1
    #  11  |   2   | trigger_id = 1, tof_2/3, OR trigger_id = 3, tof_1/3
    #  12  |   2   | trigger_id = 1 OR 2, tof_1
    #  13  |   0   | A/B and C2 not possible?
    #  14  |   3   | trigger_id = 1 OR 2 OR 3, tof_1/2
    #  15  |   3   | trigger_id = 1, 2, 3, tof_1/2/3

    # Use meshgrid to get all combinations of trigger_id and tof valid/invalid
    # Note: this generates 6 impossible occurrences where C1 is not triggered
    #    but C2 is. Those are manually removed below.
    ids = np.arange(3) + 1
    tof1s = np.array(np.concatenate((HiConstants.TOF1_BAD_VALUES, [1])))
    tof2s = np.array(np.concatenate((HiConstants.TOF2_BAD_VALUES, [2])))
    tof3s = np.array(np.concatenate((HiConstants.TOF3_BAD_VALUES, [3])))
    var_names = ["trigger_id", "tof_1", "tof_2", "tof_3"]
    data = np.meshgrid(ids, tof1s, tof2s, tof3s)
    data = [arr.flatten() for arr in data]
    # Remove impossible combinations
    good_inds = np.nonzero(
        np.logical_not(
            np.logical_and(data[0] != 3, ((data[2] >= 511) & (data[3] < 511)))
        )
    )
    data = [arr[good_inds] for arr in data]
    data_vars = {
        n: xr.DataArray(arr, dims=["event_met"])
        for n, arr in zip(var_names, data, strict=False)
    }
    synthetic_l1a_ds = xr.Dataset(
        coords={
            "event_met": xr.DataArray(
                np.arange(data_vars["trigger_id"].size), name="epoch", dims=["epoch"]
            )
        },
        data_vars=data_vars,
    )
    expected_histogram = np.array([0, 0, 1, 1, 1, 0, 2, 2, 1, 0, 2, 2, 2, 0, 3, 3])
    return synthetic_l1a_ds, expected_histogram


@mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
def test_compute_coincidence_type_and_time_deltas(
    mock_any_good_de, synthetic_trigger_id_and_tof_data
):
    """Test coverage for
    `imap_processing.hi.hi_l1b.compute_coincidence_type_and_time_deltas`."""
    new_vars = compute_coincidence_type_and_tofs(synthetic_trigger_id_and_tof_data[0])
    for var_name in [
        "coincidence_type",
        "tof_ab",
        "tof_ac1",
        "tof_bc1",
        "tof_c1c2",
    ]:
        assert var_name in new_vars
    # verify coincidence type values
    coincidence_hist, bins = np.histogram(
        new_vars["coincidence_type"], bins=np.arange(17)
    )
    np.testing.assert_array_equal(
        coincidence_hist, synthetic_trigger_id_and_tof_data[1]
    )
    # verify tof values are valid in the correct locations
    np.testing.assert_array_equal(
        new_vars["tof_ab"] != new_vars["tof_ab"].FILLVAL,
        new_vars["coincidence_type"] >= 12,
    )
    np.testing.assert_array_equal(
        new_vars["tof_ac1"] != new_vars["tof_ac1"].FILLVAL,
        np.logical_and(
            np.bitwise_and(new_vars["coincidence_type"], CoincidenceBitmap.A.value),
            np.bitwise_and(new_vars["coincidence_type"], CoincidenceBitmap.C1),
        ),
    )
    np.testing.assert_array_equal(
        new_vars["tof_bc1"] != new_vars["tof_bc1"].FILLVAL,
        np.logical_and(
            np.bitwise_and(new_vars["coincidence_type"], CoincidenceBitmap.B.value),
            np.bitwise_and(new_vars["coincidence_type"], CoincidenceBitmap.C1),
        ),
    )
    np.testing.assert_array_equal(
        new_vars["tof_c1c2"] != new_vars["tof_c1c2"].FILLVAL,
        np.logical_and(
            np.bitwise_and(new_vars["coincidence_type"], CoincidenceBitmap.C1),
            np.bitwise_and(new_vars["coincidence_type"], CoincidenceBitmap.C2),
        ),
    )


@mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
@mock.patch("imap_processing.hi.hi_l1b.parse_sensor_number", return_value=90)
@mock.patch("imap_processing.hi.hi_l1b.get_instrument_spin_phase")
@mock.patch("imap_processing.hi.hi_l1b.get_spacecraft_spin_phase")
def test_de_nominal_bin_and_spin_phase(
    spacecraft_phase_moc,
    instrument_phase_mock,
    parse_sensor_number_mock,
    any_good_de_mock,
):
    """Test coverage for de_nominal_bin_and_spin_phase."""
    # set the spacecraft_phase_mock to return an array of values between 0 and 1
    # that is rolled 30 places for easy testing
    spacecraft_phase_roll = 30
    spacecraft_phase_moc.side_effect = lambda x: np.roll(
        np.arange(0, 1, 1 / len(x)), spacecraft_phase_roll
    )
    # set the get_instrument_spin_phase mock to return an array of values between
    # 0 and 1
    instrument_phase_mock.side_effect = lambda x, y: np.arange(0, 1, 1 / len(x))
    # generate a fake dataset with epoch coordinate and event_met variable
    de_list_length = 720
    synthetic_ds = xr.Dataset(
        coords={
            "epoch": xr.DataArray(
                np.arange(de_list_length), name="epoch", dims=["epoch"]
            )
        },
        data_vars={
            "event_met": xr.DataArray(np.arange(de_list_length), dims=["epoch"])
        },
        attrs={"Logical_source": "foo_source"},
    )

    new_vars = de_nominal_bin_and_spin_phase(synthetic_ds)
    # Check spin_phase
    assert "spin_phase" in new_vars
    assert new_vars["spin_phase"].shape == (de_list_length,)
    np.testing.assert_array_equal(
        new_vars["spin_phase"].values,
        np.linspace(0, 1, de_list_length + 1, dtype=np.float32)[:-1],
    )
    # Check nominal_bin
    assert "nominal_bin" in new_vars
    expected_nominal_bin = np.roll(
        np.digitize(np.arange(0, 360, 360 / de_list_length), np.arange(90) * 4) - 1,
        spacecraft_phase_roll,
    )
    np.testing.assert_array_equal(new_vars["nominal_bin"].values, expected_nominal_bin)


@pytest.mark.parametrize(
    "sensor_number, expected_lon, expected_lat",
    [(45, 260.0, -30.0), (90, 120.0, 15.0)],
)
@mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
@mock.patch("imap_processing.hi.hi_l1b.instrument_pointing")
def test_compute_hae_coordinates(
    mock_instrument_pointing,
    mock_any_good_de,
    sensor_number,
    expected_lon,
    expected_lat,
):
    """Test coverage for compute_hae_coordinates function."""

    # Mock out the instrument_pointing function to avoid needing kernels
    def side_effect_func(et, inst_frame: SpiceFrame, to_frame):
        """
        Side effect function to replace `geometry.instrument_pointing`.

        The function signature matches the signature of `instrument_pointing`.
        The output is the same type and shape as what `instrument_pointing` returns
        (longitude, latitude) with distinct values so a lat/lon swap is detected.
        """
        assert str(sensor_number) in inst_frame.name
        return np.tile([expected_lon, expected_lat], (et.size, 1))

    mock_instrument_pointing.side_effect = side_effect_func

    # Make a fake dataset with epoch and Logical_source
    fake_dataset = xr.Dataset(
        attrs={"Logical_source": f"imap_hi_l1a_{sensor_number}sensor-de"},
        coords={
            "event_met": xr.DataArray(
                np.arange(200), name="event_met", dims=["event_met"]
            )
        },
    )

    new_vars = compute_hae_coordinates(fake_dataset)
    assert "hae_latitude" in new_vars
    assert new_vars["hae_latitude"].shape == fake_dataset.event_met.shape
    np.testing.assert_allclose(new_vars["hae_latitude"].values, expected_lat)
    assert "hae_longitude" in new_vars
    assert new_vars["hae_longitude"].shape == fake_dataset.event_met.shape
    np.testing.assert_allclose(new_vars["hae_longitude"].values, expected_lon)


@mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
@mock.patch("imap_processing.hi.hi_l1b.pd.read_csv")
@mock.patch("imap_processing.hi.hi_l1b.get_esa_to_esa_energy_step_lut")
def test_de_esa_energy_step(mock_get_esa_lut, mock_read_csv, mock_any_good_de):
    """Test coverage for de_esa_energy_step function."""
    esa_energy_step_fillval = 255
    # Packet at index 5 fails to find a matching esa_energy_step (FILLVAL).
    mock_esa_lut = mock.MagicMock(spec=EsaEnergyStepLookupTable())
    mock_esa_lut.query.side_effect = lambda a, b: np.where(
        np.arange(len(a)) == 5, esa_energy_step_fillval, np.arange(len(a))[::-1] % 9
    )
    mock_get_esa_lut.return_value = mock_esa_lut

    n_epoch = 20
    fake_dataset = xr.Dataset(
        coords={
            "epoch": xr.DataArray(np.arange(n_epoch), name="epoch", dims=["epoch"])
        },
        data_vars={
            "ccsds_met": xr.DataArray(np.arange(n_epoch) % 9, dims=["epoch"]),
            "esa_step": xr.DataArray(np.arange(n_epoch), dims=["epoch"]),
            # Pre-existing "ccsds_qf", as created by de_ccsds_qf().
            "ccsds_qf": xr.DataArray(np.zeros(n_epoch, dtype=np.uint8), dims=["epoch"]),
        },
    )
    new_vars = de_esa_energy_step(fake_dataset, xr.Dataset(), "Fake path")

    expected_esa_energy_step = np.arange(n_epoch)[::-1] % 9
    expected_esa_energy_step[5] = esa_energy_step_fillval
    np.testing.assert_array_equal(
        new_vars["esa_energy_step"].values, expected_esa_energy_step
    )
    # de_esa_energy_step modifies "ccsds_qf" on fake_dataset in place.
    expected_qf_bits = np.zeros(n_epoch, dtype=np.uint8)
    expected_qf_bits[5] = ImapHiL1bDeFlags.BAD_ESA_VOLTAGE
    np.testing.assert_array_equal(fake_dataset["ccsds_qf"].values, expected_qf_bits)


class TestDeGainTestFilter:
    """Test suite for de_gain_test_filter function."""

    @staticmethod
    def _make_hk_ds(op_modes, shcoarse_values, **hv_overrides):
        """Build a fake L1B housekeeping dataset for gain test filtering."""
        n = len(op_modes)
        hv_values = dict(NOMINAL_HV_VALUES)
        hv_values.update(hv_overrides)
        data_vars = {
            "op_mode": (["epoch"], list(op_modes)),
            "shcoarse": (["epoch"], np.asarray(shcoarse_values, dtype=float)),
        }
        for field, value in hv_values.items():
            data_vars[field] = (["epoch"], np.full(n, value))
        return xr.Dataset(data_vars)

    @staticmethod
    def _make_de_ds(
        ccsds_met_values, esa_energy_step_fillval=255, esa_step_met_values=None
    ):
        """Build a fake partial L1B direct event dataset.

        Parameters
        ----------
        esa_step_met_values : array_like or None
            Values for "esa_step_met" (the time used for gain-test good/bad
            classification). Defaults to `ccsds_met_values` for tests that
            don't care about the distinction between the two.
        """
        n_epoch = len(ccsds_met_values)
        if esa_step_met_values is None:
            esa_step_met_values = ccsds_met_values
        return xr.Dataset(
            coords={
                "epoch": xr.DataArray(np.arange(n_epoch), name="epoch", dims=["epoch"])
            },
            data_vars={
                "ccsds_met": xr.DataArray(
                    np.asarray(ccsds_met_values, dtype=float), dims=["epoch"]
                ),
                "esa_step_met": xr.DataArray(
                    np.asarray(esa_step_met_values, dtype=float), dims=["epoch"]
                ),
                "esa_energy_step": xr.DataArray(
                    (np.arange(n_epoch) % 9 + 1).astype(np.uint8),
                    dims=["epoch"],
                    attrs={"FILLVAL": esa_energy_step_fillval},
                ),
                "ccsds_qf": xr.DataArray(
                    np.zeros(n_epoch, dtype=np.uint8), dims=["epoch"]
                ),
            },
        )

    @mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=False)
    def test_no_good_direct_events(self, mock_any_good_de):
        """HV delta attrs are all NaN and dataset is otherwise unmodified."""
        fake_de_ds = xr.Dataset(attrs={"some_attr": "unchanged"})

        result = de_gain_test_filter(fake_de_ds, xr.Dataset())

        assert result is fake_de_ds
        assert result.attrs["some_attr"] == "unchanged"
        actual_hv_deltas = {
            field: result.attrs[field]
            for field in CalibrationProductConfig.GAIN_MATCH_FIELDS
        }
        assert all(np.isnan(value) for value in actual_hv_deltas.values())

    @mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
    def test_no_hvsci_segments(self, mock_any_good_de):
        """All events flagged bad, esa_energy_step all FILLVAL, attrs all NaN."""
        hk_ds = self._make_hk_ds(["OTHER", "LVSCI", "OTHER"], [1000, 1001, 1002])
        esa_energy_step_fillval = 255
        de_ds = self._make_de_ds(
            np.arange(6) + 1000, esa_energy_step_fillval=esa_energy_step_fillval
        )

        result = de_gain_test_filter(de_ds, hk_ds)

        assert result is de_ds
        assert np.all(result["esa_energy_step"].values == esa_energy_step_fillval)
        assert np.all(
            result["ccsds_qf"].values & np.uint8(ImapHiL1bDeFlags.BAD_DETECTOR_VOLTAGE)
        )
        actual_hv_deltas = {
            field: result.attrs[field]
            for field in CalibrationProductConfig.GAIN_MATCH_FIELDS
        }
        assert all(np.isnan(value) for value in actual_hv_deltas.values())

    @mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
    def test_nominal_pointing_multiple_matching_segments(self, mock_any_good_de):
        """All HVSCI segments match the reference; no events are excluded."""
        hk_ds = self._make_hk_ds(
            ["HVSCI", "HVSCI", "HVSCI", "OTHER", "HVSCI", "HVSCI", "HVSCI"],
            [1000, 1001, 1002, 1003, 1004, 1005, 1006],
        )
        de_ds = self._make_de_ds([1000, 1001, 1002, 1004, 1005, 1006])
        original_esa_energy_step = de_ds["esa_energy_step"].values.copy()

        result = de_gain_test_filter(de_ds, hk_ds)

        assert result is de_ds
        # No events fall outside a matching segment, so nothing is forced to
        # FILLVAL and no BAD_DETECTOR_VOLTAGE bits are set.
        np.testing.assert_array_equal(
            result["esa_energy_step"].values, original_esa_energy_step
        )
        assert np.all(
            result["ccsds_qf"].values & np.uint8(ImapHiL1bDeFlags.BAD_DETECTOR_VOLTAGE)
            == 0
        )
        expected_hv_deltas = CalibrationProductConfig.compute_gain_match_values(
            NOMINAL_HV_VALUES
        )
        actual_hv_deltas = {
            field: result.attrs[field]
            for field in CalibrationProductConfig.GAIN_MATCH_FIELDS
        }
        assert actual_hv_deltas == pytest.approx(expected_hv_deltas)

    @pytest.mark.parametrize(
        "field, offset",
        [
            ("cem_f", 300.0),
            # Smallest MCP back gain test step, as measured on 2026-02-09.
            ("mcp_b", 49.4),
        ],
    )
    @mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
    def test_mid_pointing_gain_test_excluded(self, mock_any_good_de, field, offset):
        """A HVSCI segment drifting outside tolerance is excluded as a gain test."""
        hk_ds = self._make_hk_ds(
            [
                "HVSCI",
                "HVSCI",
                "HVSCI",
                "OTHER",
                "HVSCI",
                "HVSCI",
                "HVSCI",
                "OTHER",
                "HVSCI",
                "HVSCI",
                "HVSCI",
            ],
            [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010],
        )
        # The middle HVSCI segment (indices 4-6) has one field drift beyond
        # its HiConstants.GAIN_TEST_HV_DELTA_V tolerance, simulating a
        # mid-pointing gain test.
        assert HiConstants.GAIN_TEST_HV_DELTA_V[field] < offset
        hk_ds[field].values[4:7] = NOMINAL_HV_VALUES[field] + offset

        # One direct event per housekeeping packet's MET.
        de_ds = self._make_de_ds([1000, 1001, 1002, 1004, 1005, 1006, 1008, 1009, 1010])
        esa_energy_step_fillval = de_ds["esa_energy_step"].attrs["FILLVAL"]
        original_esa_energy_step = de_ds["esa_energy_step"].values.copy()

        result = de_gain_test_filter(de_ds, hk_ds)

        assert result is de_ds
        expected_bad_mask = np.array(
            [False, False, False, True, True, True, False, False, False]
        )
        expected_esa_energy_step = np.where(
            expected_bad_mask, esa_energy_step_fillval, original_esa_energy_step
        )
        np.testing.assert_array_equal(
            result["esa_energy_step"].values, expected_esa_energy_step
        )
        expected_qf_bits = np.where(
            expected_bad_mask, np.uint8(ImapHiL1bDeFlags.BAD_DETECTOR_VOLTAGE), 0
        )
        np.testing.assert_array_equal(result["ccsds_qf"].values, expected_qf_bits)

        # HV delta attrs reflect the pointing's reference (first segment),
        # which is unaffected by the excluded mid-pointing gain test segment.
        expected_hv_deltas = CalibrationProductConfig.compute_gain_match_values(
            NOMINAL_HV_VALUES
        )
        actual_hv_deltas = {
            field: result.attrs[field]
            for field in CalibrationProductConfig.GAIN_MATCH_FIELDS
        }
        assert actual_hv_deltas == pytest.approx(expected_hv_deltas)

    @mock.patch("imap_processing.hi.hi_l1b.any_good_direct_events", return_value=True)
    def test_uses_esa_step_met_not_ccsds_met(self, mock_any_good_de):
        """Classification uses esa_step_met, not the delayed ccsds_met.

        On real flight data, a packet's ccsds_met (creation time) can lag its
        esa_step_met (when the ESA was actually stepped, i.e. when data
        collection began) by tens to over a hundred seconds -- enough to
        spill a packet's ccsds_met across a good/bad segment boundary. Using
        ccsds_met for classification would wrongly flag this event bad.
        """
        hk_ds = self._make_hk_ds(
            ["HVSCI", "HVSCI", "HVSCI"],
            [1000, 1001, 1002],
        )
        # ccsds_met is far outside the only HVSCI segment (which ends at
        # MET 1002), simulating flight-software packet-creation delay, but
        # esa_step_met correctly falls within it.
        de_ds = self._make_de_ds([1090], esa_step_met_values=[1001])

        result = de_gain_test_filter(de_ds, hk_ds)

        assert result is de_ds
        assert (
            result["esa_energy_step"].values[0]
            != (de_ds["esa_energy_step"].attrs["FILLVAL"])
        )
        assert (
            result["ccsds_qf"].values[0]
            & np.uint8(ImapHiL1bDeFlags.BAD_DETECTOR_VOLTAGE)
        ) == 0


class TestComputeReferenceHvValues:
    """Test suite for compute_reference_hv_values function."""

    def test_compute_reference_hv_values(self):
        """Test that the median of each GAIN_TEST_HV_DELTA_V field is returned."""
        n = 5
        fields = list(HiConstants.GAIN_TEST_HV_DELTA_V)
        data_vars = {
            field: (["epoch"], np.arange(n, dtype=float) + i * 100)
            for i, field in enumerate(fields)
        }
        hk_segment_ds = xr.Dataset(data_vars, coords={"epoch": np.arange(n)})

        result = compute_reference_hv_values(hk_segment_ds)

        assert set(result.keys()) == set(fields)
        for i, field in enumerate(fields):
            expected_median = float(np.median(np.arange(n) + i * 100))
            assert result[field] == expected_median
            assert isinstance(result[field], float)


class TestGetEsaToEsaEnergyStepLut:
    """Test suite for get_esa_to_esa_energy_step_lut function."""

    def setup_method(self):
        """Set up test fixtures before each test method."""
        # Mock the EsaEnergyStepLookupTable class
        self.mock_lut = mock.Mock(spec=EsaEnergyStepLookupTable())

        # Sample ESA energies lookup table
        self.esa_energies_lut = pd.DataFrame(
            {
                "inner_esa_voltage": [-100.0, -200.0, -300.0],
                "outer_esa_voltage": [50.0, 100.0, 150.0],
                "inner_esa_delta_v": [5.0, 5.0, 5.0],
                "outer_esa_delta_v": [2.5, 2.5, 2.5],
                "esa_energy_step": [1, 2, 3],
            }
        )

    def create_mock_dataset(
        self,
        op_modes,
        esa_steps,
        inner_esa_state,
        inner_esa_hi,
        inner_esa_lo,
        outer_esa_values,
        shcoarse_values,
        **hv_overrides,
    ):
        """Helper method to create mock L1B housekeeping dataset."""
        n = len(op_modes)
        hv_values = dict(NOMINAL_HV_VALUES)
        hv_values.update(hv_overrides)
        data_vars = {
            "op_mode": (["epoch"], op_modes),
            "sci_esa_step": (["epoch"], esa_steps),
            "inner_esa_state": (["epoch"], inner_esa_state),
            "inner_esa_hi": (["epoch"], inner_esa_hi),
            "inner_esa_lo": (["epoch"], inner_esa_lo),
            "outer_esa": (["epoch"], outer_esa_values),
            "shcoarse": (["epoch"], shcoarse_values),
        }
        for field, value in hv_values.items():
            data_vars[field] = (["epoch"], np.full(n, value))
        return xr.Dataset(data_vars)

    @mock.patch("imap_processing.hi.hi_l1b.EsaEnergyStepLookupTable")
    def test_basic_functionality_single_hvsci_segment(self, mock_lut_class):
        """Test basic functionality with a single HVSCI segment."""
        mock_lut_class.return_value = self.mock_lut

        # Create test data with single HVSCI segment
        l1b_hk_ds = self.create_mock_dataset(
            op_modes=["HVSCI", "HVSCI", "HVSCI", "HVSCI"],
            esa_steps=[1, 1, 2, 2],
            inner_esa_state=["HI", "HI", "HI", "HI"],
            inner_esa_hi=[
                -98.0,
                -102.0,
                -198.0,
                -202.0,
            ],  # Should match steps 1 and 2
            inner_esa_lo=[0, 0, 0, 0],
            outer_esa_values=[49.0, 51.0, 99.0, 101.0],
            shcoarse_values=[1000, 1001, 1002, 1003],
        )

        lut = get_esa_to_esa_energy_step_lut(l1b_hk_ds, self.esa_energies_lut)

        # Verify LUT was instantiated
        mock_lut_class.assert_called_once()

        # Verify add_entry was called for each ESA step
        assert self.mock_lut.add_entry.call_count == 2

        # Check the calls made to add_entry
        calls = self.mock_lut.add_entry.call_args_list

        # First call should be for esa_step 1
        assert calls[0][0] == (
            1000,
            1003,
            1,
            1,
        )  # start_time, end_time, esa_step, esa_energy_step

        # Second call should be for esa_step 2
        assert calls[1][0] == (1000, 1003, 2, 2)

        assert lut == self.mock_lut

    @mock.patch("imap_processing.hi.hi_l1b.EsaEnergyStepLookupTable")
    def test_multiple_hvsci_segments(self, mock_lut_class):
        """Test with multiple separate HVSCI segments."""
        mock_lut_class.return_value = self.mock_lut

        l1b_hk_ds = self.create_mock_dataset(
            op_modes=["OTHER", "HVSCI", "HVSCI", "OTHER", "HVSCI", "HVSCI"],
            esa_steps=[1, 1, 1, 2, 2, 2],
            inner_esa_state=["LO", "LO", "LO", "LO", "LO", "LO"],
            inner_esa_hi=[0, 0, 0, 0, 0, 0],
            inner_esa_lo=[-100.0, -98.0, -102.0, -200.0, -198.0, -202.0],
            outer_esa_values=[50.0, 49.0, 51.0, 100.0, 99.0, 101.0],
            shcoarse_values=[1000, 1001, 1002, 1003, 1004, 1005],
        )

        _ = get_esa_to_esa_energy_step_lut(l1b_hk_ds, self.esa_energies_lut)

        # Should have 2 calls to add_entry (one for each segment)
        assert self.mock_lut.add_entry.call_count == 2

        calls = self.mock_lut.add_entry.call_args_list
        # First segment: indices 1-2, esa_step 1
        assert calls[0][0] == (1001, 1002, 1, 1)
        # Second segment: indices 4-5, esa_step 2
        assert calls[1][0] == (1004, 1005, 2, 2)

    @mock.patch("imap_processing.hi.hi_l1b.EsaEnergyStepLookupTable")
    def test_no_hvsci_segments(self, mock_lut_class):
        """Test with no HVSCI segments."""
        mock_lut_class.return_value = self.mock_lut

        l1b_hk_ds = self.create_mock_dataset(
            op_modes=["OTHER", "LVSCI", "LVSCI"],
            esa_steps=[1, 2, 3],
            inner_esa_state=["HI", "HI", "HI"],
            inner_esa_hi=[-100.0, -200.0, -300.0],
            inner_esa_lo=[-100.0, -200.0, -300.0],
            outer_esa_values=[50.0, 100.0, 150.0],
            shcoarse_values=[1000, 1001, 1002],
        )

        lut = get_esa_to_esa_energy_step_lut(l1b_hk_ds, self.esa_energies_lut)

        # No add_entry calls should be made
        self.mock_lut.add_entry.assert_not_called()
        assert lut == self.mock_lut

    @mock.patch("imap_processing.hi.hi_l1b.EsaEnergyStepLookupTable")
    @mock.patch("imap_processing.hi.hi_l1b.logger")
    def test_no_voltage_match_found(self, mock_logger, mock_lut_class):
        """Test when no matching ESA energy is found."""
        mock_lut_class.return_value = self.mock_lut

        l1b_hk_ds = self.create_mock_dataset(
            op_modes=["HVSCI", "HVSCI"],
            esa_steps=[1, 1],
            inner_esa_state=["HI", "LO"],
            inner_esa_hi=[-500.0, -500.0],  # No match in lookup table
            inner_esa_lo=[-500.0, -500.0],
            outer_esa_values=[500.0, 500.0],
            shcoarse_values=[1000, 1001],
        )

        _ = get_esa_to_esa_energy_step_lut(l1b_hk_ds, self.esa_energies_lut)

        # Should log critical error
        mock_logger.critical.assert_called_once()
        assert (
            "No esa_energy_step matches found" in mock_logger.critical.call_args[0][0]
        )

        # No add_entry should be called
        self.mock_lut.add_entry.assert_not_called()

    @mock.patch("imap_processing.hi.hi_l1b.EsaEnergyStepLookupTable")
    @mock.patch("imap_processing.hi.hi_l1b.logger")
    def test_multiple_voltage_matches_found(self, mock_logger, mock_lut_class):
        """Test when multiple matching ESA energies are found."""
        mock_lut_class.return_value = self.mock_lut

        # Create lookup table with overlapping voltage ranges
        overlapping_lut = pd.DataFrame(
            {
                "inner_esa_voltage": [-100.0, -102.0],  # Overlapping ranges
                "outer_esa_voltage": [50.0, 52.0],
                "inner_esa_delta_v": [10.0, 10.0],  # Large deltas create overlap
                "outer_esa_delta_v": [10.0, 10.0],
                "esa_energy_step": [1, 2],
            }
        )

        l1b_hk_ds = self.create_mock_dataset(
            op_modes=["HVSCI", "HVSCI"],
            esa_steps=[1, 1],
            inner_esa_state=["HI", "LO"],
            inner_esa_hi=[-101.0, 0],  # Matches both rows
            inner_esa_lo=[0, -101.0],  # Matches both rows
            outer_esa_values=[51.0, 51.0],
            shcoarse_values=[1000, 1001],
        )

        _ = get_esa_to_esa_energy_step_lut(l1b_hk_ds, overlapping_lut)

        # Should log critical error for multiple matches
        mock_logger.critical.assert_called_once()
        assert (
            "Multiple esa_energy_step matches found"
            in mock_logger.critical.call_args[0][0]
        )

        # No add_entry should be called
        self.mock_lut.add_entry.assert_not_called()

    @mock.patch("imap_processing.hi.hi_l1b.EsaEnergyStepLookupTable")
    def test_single_data_point_segment(self, mock_lut_class):
        """Test with HVSCI segment containing only one data point."""
        mock_lut_class.return_value = self.mock_lut

        l1b_hk_ds = self.create_mock_dataset(
            op_modes=["HVSCI"],
            esa_steps=[1],
            inner_esa_state=["HI"],
            inner_esa_hi=[-100.0],
            inner_esa_lo=[-100.0],
            outer_esa_values=[50.0],
            shcoarse_values=[1000],
        )

        _ = get_esa_to_esa_energy_step_lut(l1b_hk_ds, self.esa_energies_lut)

        # Should still work with single data point
        self.mock_lut.add_entry.assert_called_once_with(1000, 1000, 1, 1)

    @mock.patch("imap_processing.hi.hi_l1b.EsaEnergyStepLookupTable")
    def test_esa_step_not_in_segment(self, mock_lut_class):
        """Test when an ESA step doesn't appear in a particular HVSCI segment."""
        mock_lut_class.return_value = self.mock_lut

        l1b_hk_ds = self.create_mock_dataset(
            op_modes=["OTHER", "HVSCI", "HVSCI", "OTHER"],
            esa_steps=[1, 2, 2, 1],  # ESA step 1 not in HVSCI segment
            inner_esa_state=["HI", "HI", "HI", "HI"],
            inner_esa_hi=[-100.0, -198.0, -202.0, -100.0],
            inner_esa_lo=[0, 0, 0, 0],
            outer_esa_values=[50.0, 99.0, 101.0, 50.0],
            shcoarse_values=[1000, 1001, 1002, 1003],
        )

        _ = get_esa_to_esa_energy_step_lut(l1b_hk_ds, self.esa_energies_lut)

        # Only ESA step 2 should be processed (it's the only one in HVSCI segment)
        self.mock_lut.add_entry.assert_called_once_with(1001, 1002, 2, 2)

    @pytest.mark.external_test_data
    def test_cal_data(self, hi_l1_test_data_path):
        """Test with calibration data."""
        l1b_hk_ds = load_cdf(
            hi_l1_test_data_path
            / "imap_hi_l1b_90sensor-hk_20241105-repoint00099_v001.cdf"
        )
        # Create a esa energies pandas DataFrame
        esa_energies_lut_data = {
            "esa_energy_step": [0, 1, 2, 3, 4, 5, 6, 7, 8, 9],
            "nominal_central_energy": [
                np.nan,
                0.50,
                0.75,
                1.10,
                1.65,
                2.50,
                3.75,
                5.70,
                8.52,
                12.8,
            ],
            "inner_esa_voltage": [
                0,
                -472,
                -713,
                -1010,
                -1524,
                -2060,
                -2870,
                -4107,
                -5908,
                -8625,
            ],
            "inner_esa_delta_v": [25, 25, 25, 25, 25, 25, 25, 25, 25, 25],
            "outer_esa_voltage": [0, 122, 164, 213, 270, 718, 1232, 2034, 3185, 4911],
            "outer_esa_delta_v": [25, 25, 25, 25, 25, 25, 25, 25, 25, 25],
        }
        esa_energies_lut = pd.DataFrame(esa_energies_lut_data)

        lut = get_esa_to_esa_energy_step_lut(l1b_hk_ds, esa_energies_lut)

        # Check the generated lookup table
        # We expect 1 dataframe entry per esa step in the range [1, 9]
        np.testing.assert_array_equal(lut.df["esa_step"].values, np.arange(9) + 1)


class TestDeEsaStepMet:
    """Tests for de_esa_step_met function."""

    def test_computes_esa_step_met(self):
        """Test that esa_step_met calculation from seconds and milliseconds."""
        ds = xr.Dataset(
            coords={"epoch": [0, 1, 2], "event_met": [0.0, 1.0]},
            data_vars={
                "esa_step_seconds": (
                    ["epoch"],
                    np.array([100, 200, 300], dtype=np.uint32),
                ),
                "esa_step_milliseconds": (
                    ["epoch"],
                    np.array([500, 250, 750], dtype=np.uint16),
                ),
                "trigger_id": xr.DataArray(
                    [1, 2], dims=["event_met"], attrs={"FILLVAL": 0}
                ),
            },
        )
        result = de_esa_step_met(ds)
        expected = np.array([100.5, 200.25, 300.75])
        np.testing.assert_array_almost_equal(result["esa_step_met"].values, expected)


class TestDeQualityFlag:
    """Tests for de_quality_flag function."""

    # Spin table: 20 spins of 15 s starting at MET 1000. An ESA step that
    # starts at MET 1000 ends 8 spins later, at MET 1120.
    SPIN_DF = pd.DataFrame(
        {
            "spin_start_met": 1000.0 + 15.0 * np.arange(20),
            "spin_period_sec": np.full(20, 15.0),
        }
    )

    @staticmethod
    def _dataset(
        event_met,
        de_tag=None,
        ccsds_index=None,
        esa_step_met=(1000.0,),
        ccsds_met=(1123.0,),
        last_spin_num=None,
        trigger_id_fill=False,
    ):
        n_events = len(event_met)
        if de_tag is None:
            de_tag = np.full(n_events, 100)
        if ccsds_index is None:
            ccsds_index = np.zeros(n_events)
        if last_spin_num is None:
            last_spin_num = np.full(len(esa_step_met), 8)
        trigger_id = np.full(n_events, 65535 if trigger_id_fill else 1)
        return xr.Dataset(
            coords={
                "event_met": np.asarray(event_met, dtype=np.float64),
                "epoch": np.arange(len(esa_step_met)),
            },
            data_vars={
                "de_tag": (["event_met"], np.asarray(de_tag, dtype=np.uint16)),
                "ccsds_index": (["event_met"], np.asarray(ccsds_index, dtype=np.int32)),
                "trigger_id": xr.DataArray(
                    trigger_id.astype(np.uint16),
                    dims=["event_met"],
                    attrs={"FILLVAL": 65535},
                ),
                "esa_step_met": (["epoch"], np.asarray(esa_step_met, dtype=float)),
                "ccsds_met": (["epoch"], np.asarray(ccsds_met, dtype=float)),
                "last_spin_num": (
                    ["epoch"],
                    np.asarray(last_spin_num, dtype=np.uint8),
                ),
                "quality_flag": (["event_met"], np.zeros(n_events, np.uint16)),
            },
        )

    @pytest.fixture(autouse=True)
    def _spin_data(self):
        with mock.patch(
            "imap_processing.hi.hi_l1b.get_spin_data", return_value=self.SPIN_DF
        ) as mock_get_spin_data:
            self.mock_get_spin_data = mock_get_spin_data
            yield

    def test_flyback_flag_set(self):
        """Test that FLYBACK is set only for events in the first ticks."""
        de_tag = np.array([0, 1, 2, 3, 4, 100])
        event_met = 1000.0 + de_tag * HiConstants.DE_CLOCK_TICK_S
        result = de_quality_flag(self._dataset(event_met, de_tag=de_tag))
        flyback = ImapHiL1bDeEventFlags.FLYBACK
        np.testing.assert_array_equal(
            result["quality_flag"].values, [flyback, flyback, flyback, 0, 0, 0]
        )
        assert result["quality_flag"].dtype == np.uint16
        self.mock_get_spin_data.assert_called_once_with(use_corrected_spin_start=False)

    def test_fill_event_not_flagged(self):
        """Test that the fill event for a pointing with no events is not flagged."""
        result = de_quality_flag(
            self._dataset([1119.999], de_tag=[65535], trigger_id_fill=True)
        )
        np.testing.assert_array_equal(result["quality_flag"].values, [0])
        self.mock_get_spin_data.assert_not_called()

    def test_end_of_esa_step_flag_set(self):
        """Test that END_OF_ESA_STEP is set for events in the last 30 ms."""
        end_met = 1120.0
        event_met = [end_met - 0.031, end_met - 0.030, end_met - 0.029, end_met - 0.001]
        result = de_quality_flag(self._dataset(event_met))
        end = ImapHiL1bDeEventFlags.END_OF_ESA_STEP
        np.testing.assert_array_equal(result["quality_flag"].values, [0, end, end, end])

    def test_end_of_esa_step_per_step(self):
        """Test that each ESA step uses its own end, from its last-spin packet."""
        # Packets 0 (spin 4) and 1 (spin 8) share the ESA step ending at 1120;
        # packet 2 is the next ESA step, ending at 1240.
        event_met = [1119.99, 1121.0, 1239.99]
        result = de_quality_flag(
            self._dataset(
                event_met,
                ccsds_index=[1, 2, 2],
                esa_step_met=(1000.0, 1000.0, 1120.0),
                ccsds_met=(1060.0, 1123.0, 1243.0),
                last_spin_num=(4, 8, 8),
            )
        )
        end = ImapHiL1bDeEventFlags.END_OF_ESA_STEP
        np.testing.assert_array_equal(result["quality_flag"].values, [end, 0, end])

    def test_end_of_esa_step_unresolvable_step(self, caplog):
        """Test that an ESA step not covered by the spin table is left unflagged."""
        # The packet is created less than 8 spins into the spin table
        result = de_quality_flag(self._dataset([1049.99], ccsds_met=(1050.0,)))
        np.testing.assert_array_equal(result["quality_flag"].values, [0])
        assert "Unable to find the end of 1 ESA step(s)" in caplog.text
        assert "1000.0" in caplog.text

    def test_end_of_esa_step_missing_last_packet(self, caplog):
        """Test that an ESA step with no packet from its last spin is unflagged."""
        # Enough spin history that the spin-4 packet at 1063 resolves, to the
        # wrong end (1060), if it is used as the anchor.
        self.mock_get_spin_data.return_value = pd.DataFrame(
            {
                "spin_start_met": 880.0 + 15.0 * np.arange(30),
                "spin_period_sec": np.full(30, 15.0),
            }
        )
        event_met = [1059.99, 1119.99]

        # Control: anchored on 1063, the event at 1059.99 would be flagged.
        result = de_quality_flag(
            self._dataset(event_met, ccsds_met=(1063.0,), last_spin_num=(8,))
        )
        assert result["quality_flag"].values[0] != 0

        result = de_quality_flag(
            self._dataset(event_met, ccsds_met=(1063.0,), last_spin_num=(4,))
        )
        np.testing.assert_array_equal(result["quality_flag"].values, [0, 0])
        assert "Unable to find the end of 1 ESA step(s)" in caplog.text
        assert "1000.0" in caplog.text

    @pytest.mark.parametrize("start_met", [1000.0, 482372988.0])
    @pytest.mark.parametrize(
        "spin_offset_s, esa_step_ms, spin_period_s",
        [
            # esa_step_met equals the spin start
            (0.0, 0, 15.0),
            # esa_step_met (1 ms resolution) after the spin start
            (0.0003, 1, 15.0),
            # esa_step_met before the spin start
            (0.0007, 0, 15.0002),
        ],
    )
    def test_end_of_esa_step_matches_exposure_ticks(
        self, start_met, spin_offset_s, esa_step_ms, spin_period_s
    ):
        """Test that flagged events and dropped exposure ticks are the same ticks."""
        tick_s = HiConstants.DE_CLOCK_TICK_S
        spin_start_met = start_met + spin_offset_s + spin_period_s * np.arange(20)
        spin_df = pd.DataFrame(
            {
                "spin_start_met": spin_start_met,
                "spin_period_sec": np.full(20, spin_period_s),
            }
        )
        self.mock_get_spin_data.return_value = spin_df
        # Same arithmetic L1A uses for the ESA step MET and event METs.
        esa_step_met = np.float64(start_met) + esa_step_ms * MILLISECOND_TO_S
        step_end_met = spin_start_met[8]
        ccsds_met = start_met + 123.0
        n_ticks = int(np.ceil((step_end_met - esa_step_met) / tick_s))
        de_tag = np.arange(n_ticks)
        event_met = esa_step_met + de_tag * tick_s

        result = de_quality_flag(
            self._dataset(
                event_met,
                de_tag=de_tag,
                esa_step_met=(esa_step_met,),
                ccsds_met=(ccsds_met,),
            )
        )
        exposure_ticks = hi_l1c.get_de_clock_ticks_for_esa_step(
            ccsds_met, esa_step_met, spin_df
        )

        # Compare tick indices: at flight MET, comparing METs with a relative
        # tolerance would hide a whole-tick mismatch.
        kept_idx = np.rint((exposure_ticks - esa_step_met) / tick_s).astype(int)
        flagged = result["quality_flag"].values != 0
        flagged_idx = de_tag[flagged]
        # Every tick is either kept for exposure or has its events flagged,
        # never both.
        assert np.intersect1d(kept_idx, flagged_idx).size == 0
        np.testing.assert_array_equal(
            np.sort(np.concatenate([kept_idx, flagged_idx])), de_tag
        )
        end_flagged = (
            result["quality_flag"].values & ImapHiL1bDeEventFlags.END_OF_ESA_STEP
        ) != 0
        # The last 30 ms (about 15 ticks) are flagged, the rest kept.
        np.testing.assert_array_equal(
            de_tag[end_flagged],
            de_tag[event_met >= step_end_met - HiConstants.ESA_STEP_END_EXCLUSION_S],
        )
        assert 14 <= end_flagged.sum() <= 16
        if spin_offset_s == 0 and esa_step_ms == 0:
            assert kept_idx[-1] == 60015
            np.testing.assert_array_equal(
                de_tag[end_flagged], np.arange(60016, n_ticks)
            )


class TestDeCcsdsQf:
    """Tests for de_ccsds_qf function."""

    def test_packet_full_flag_set(self):
        """Test that PACKET_FULL flag is set for packets with 664 events."""
        n_packets = 3
        # Create events: packet 0 has 664 events, packet 1 has 100, packet 2 has 664
        ccsds_indices = np.concatenate(
            [
                np.zeros(664, dtype=np.uint16),  # 664 events for packet 0
                np.ones(100, dtype=np.uint16),  # 100 events for packet 1
                np.full(664, 2, dtype=np.uint16),  # 664 events for packet 2
            ]
        )
        ds = xr.Dataset(
            coords={
                "epoch": np.arange(n_packets),
                "event_met": np.arange(len(ccsds_indices), dtype=np.float64),
            },
            data_vars={
                "ccsds_index": (["event_met"], ccsds_indices),
                "trigger_id": xr.DataArray(
                    np.ones(len(ccsds_indices), dtype=np.uint8),
                    dims=["event_met"],
                    attrs={"FILLVAL": 0},
                ),
                "spin_invalids": (["epoch"], np.zeros(n_packets, dtype=np.uint8)),
            },
        )
        result = de_ccsds_qf(ds)
        # Packet 0 and 2 should have PACKET_FULL flag (1), packet 1 should be 0
        assert result["ccsds_qf"].values[0] == ImapHiL1bDeFlags.PACKET_FULL
        assert result["ccsds_qf"].values[1] == 0
        assert result["ccsds_qf"].values[2] == ImapHiL1bDeFlags.PACKET_FULL

    def test_no_full_packets(self):
        """Test that no flags are set when no packets are full."""
        n_packets = 2
        ccsds_indices = np.concatenate(
            [
                np.zeros(100, dtype=np.uint16),
                np.ones(200, dtype=np.uint16),
            ]
        )
        ds = xr.Dataset(
            coords={
                "epoch": np.arange(n_packets),
                "event_met": np.arange(len(ccsds_indices), dtype=np.float64),
            },
            data_vars={
                "ccsds_index": (["event_met"], ccsds_indices),
                "trigger_id": xr.DataArray(
                    np.ones(len(ccsds_indices), dtype=np.uint8),
                    dims=["event_met"],
                    attrs={"FILLVAL": 0},
                ),
                "spin_invalids": (["epoch"], np.zeros(n_packets, dtype=np.uint8)),
            },
        )
        result = de_ccsds_qf(ds)
        assert result["ccsds_qf"].values[0] == 0
        assert result["ccsds_qf"].values[1] == 0

    def test_spin_invalid_flag_set(self):
        """Test that BADSPIN flag is set for packets with nonzero spin_invalids."""
        n_packets = 3
        ccsds_indices = np.concatenate(
            [
                np.zeros(10, dtype=np.uint16),
                np.ones(10, dtype=np.uint16),
                np.full(10, 2, dtype=np.uint16),
            ]
        )
        ds = xr.Dataset(
            coords={
                "epoch": np.arange(n_packets),
                "event_met": np.arange(len(ccsds_indices), dtype=np.float64),
            },
            data_vars={
                "ccsds_index": (["event_met"], ccsds_indices),
                "trigger_id": xr.DataArray(
                    np.ones(len(ccsds_indices), dtype=np.uint8),
                    dims=["event_met"],
                    attrs={"FILLVAL": 0},
                ),
                # Packet 1 has an invalid spin, packets 0 and 2 do not
                "spin_invalids": (
                    ["epoch"],
                    np.array([0, 1, 0], dtype=np.uint8),
                ),
            },
        )
        result = de_ccsds_qf(ds)
        np.testing.assert_array_equal(
            result["ccsds_qf"].values, [0, ImapHiL1bDeFlags.BADSPIN, 0]
        )

    def test_spin_invalid_and_packet_full_flags_combined(self):
        """Test that BADSPIN and PACKET_FULL flags can be set together."""
        n_packets = 2
        ccsds_indices = np.concatenate(
            [
                np.zeros(664, dtype=np.uint16),  # 664 events for packet 0
                np.ones(10, dtype=np.uint16),
            ]
        )
        ds = xr.Dataset(
            coords={
                "epoch": np.arange(n_packets),
                "event_met": np.arange(len(ccsds_indices), dtype=np.float64),
            },
            data_vars={
                "ccsds_index": (["event_met"], ccsds_indices),
                "trigger_id": xr.DataArray(
                    np.ones(len(ccsds_indices), dtype=np.uint8),
                    dims=["event_met"],
                    attrs={"FILLVAL": 0},
                ),
                # Packet 0 is both full and has an invalid spin
                "spin_invalids": (
                    ["epoch"],
                    np.array([1, 0], dtype=np.uint8),
                ),
            },
        )
        result = de_ccsds_qf(ds)
        np.testing.assert_array_equal(
            result["ccsds_qf"].values,
            [ImapHiL1bDeFlags.PACKET_FULL | ImapHiL1bDeFlags.BADSPIN, 0],
        )

    def test_no_valid_direct_events_all_fill_trigger_id(self):
        """de_ccsds_qf returns all zeros when trigger_id is entirely FILLVAL."""
        n_packets = 3
        # Some arbitrary, in-range CCSDS indices that would normally map to packets
        ccsds_indices = np.array([0, 0, 1, 1, 2, 2, 0, 1, 2], dtype=np.uint16)
        n_events = len(ccsds_indices)
        # All trigger_id values are set to the FILLVAL (0),
        # meaning no valid direct events
        trigger_fillval = 0
        ds = xr.Dataset(
            coords={
                "epoch": np.arange(n_packets),
                "event_met": np.arange(n_events, dtype=np.float64),
            },
            data_vars={
                "ccsds_index": (["event_met"], ccsds_indices),
                "trigger_id": xr.DataArray(
                    np.full(n_events, trigger_fillval, dtype=np.uint8),
                    dims=["event_met"],
                    attrs={"FILLVAL": trigger_fillval},
                ),
                "spin_invalids": (["epoch"], np.zeros(n_packets, dtype=np.uint8)),
            },
        )
        result = de_ccsds_qf(ds)
        # With no valid direct events, all CCSDS quality flags should be zero
        assert "ccsds_qf" in result
        assert result["ccsds_qf"].shape[0] == n_packets
        assert np.all(result["ccsds_qf"].values == 0)

    def test_ccsds_index_fillvals_ignored(self):
        """de_ccsds_qf returns all zeros when ccsds_index includes FILLVALs (65535)."""
        n_packets = 2
        fillval = np.uint16(65535)
        # Include some events with CCSDS index FILLVAL that should be ignored
        ccsds_indices = np.array([fillval, fillval, 0, 0, 1, 1], dtype=np.uint16)
        n_events = len(ccsds_indices)
        ds = xr.Dataset(
            coords={
                "epoch": np.arange(n_packets),
                "event_met": np.arange(n_events, dtype=np.float64),
            },
            data_vars={
                "ccsds_index": (["event_met"], ccsds_indices),
                "trigger_id": xr.DataArray(
                    np.ones(n_events, dtype=np.uint8),
                    dims=["event_met"],
                    attrs={"FILLVAL": 0},
                ),
                "spin_invalids": (["epoch"], np.zeros(n_packets, dtype=np.uint8)),
            },
        )
        result = de_ccsds_qf(ds)
        # No packet reaches the full-packet threshold;
        # FILLVAL indices must not cause errors
        assert "ccsds_qf" in result
        assert result["ccsds_qf"].shape[0] == n_packets
        assert np.all(result["ccsds_qf"].values == 0)


def _ticks(seconds):
    """Convert seconds to the nearest DE clock tick."""
    return np.round(np.asarray(seconds) / HiConstants.DE_CLOCK_TICK_S).astype(np.uint16)


class TestDeReassignLateEvents:
    """Tests for de_reassign_late_events function."""

    @staticmethod
    def _dataset(esa_step_met, ccsds_met, ccsds_index, de_tag):
        esa_step_met = np.asarray(esa_step_met, dtype=np.float64)
        ccsds_index = np.asarray(ccsds_index, dtype=np.uint16)
        de_tag = np.asarray(de_tag, dtype=np.uint16)
        event_met = (
            esa_step_met[ccsds_index.astype(np.int64)]
            + de_tag * HiConstants.DE_CLOCK_TICK_S
        )
        return xr.Dataset(
            coords={
                "epoch": np.arange(len(esa_step_met)),
                "event_met": xr.DataArray(
                    event_met, dims=["event_met"], attrs={"UNITS": "s"}
                ),
            },
            data_vars={
                "esa_step_met": (["epoch"], esa_step_met),
                "ccsds_met": (["epoch"], np.asarray(ccsds_met, dtype=np.uint32)),
                "ccsds_index": (["event_met"], ccsds_index),
                "de_tag": (["event_met"], de_tag),
                "quality_flag": (["event_met"], np.zeros(len(de_tag), np.uint16)),
                "trigger_id": xr.DataArray(
                    np.ones(len(de_tag), dtype=np.uint8),
                    dims=["event_met"],
                    attrs={"FILLVAL": 0},
                ),
            },
        )

    def test_late_events_moved_to_preceding_packet(self):
        """Late DEs in the first packet of an ESA step move to the prior packet."""
        ds = self._dataset(
            esa_step_met=[1000, 1000, 1120, 1120],
            ccsds_met=[1060, 1120, 1180, 1240],
            ccsds_index=[0, 1, 2, 2, 3],
            de_tag=_ticks([10, 100, 5, 100, 100]),
        )
        result = de_reassign_late_events(ds)

        np.testing.assert_array_equal(result["ccsds_index"].values, [0, 1, 2, 1, 3])
        assert result["ccsds_index"].dtype == np.uint16
        expected_met = ds["event_met"].values.copy()
        expected_met[3] = 1000 + ds["de_tag"].values[3] * HiConstants.DE_CLOCK_TICK_S
        np.testing.assert_array_equal(result["event_met"].values, expected_met)
        assert result["event_met"].attrs == ds["event_met"].attrs
        reassigned = ImapHiL1bDeEventFlags.PACKET_SHIFTED_DE
        np.testing.assert_array_equal(
            result["quality_flag"].values, [0, 0, 0, reassigned, 0]
        )

    def test_mixed_second_packet_of_step_moved(self):
        """A mixed packet in the same ESA step moves its late DEs too."""
        ds = self._dataset(
            esa_step_met=[1000, 1000],
            ccsds_met=[1060, 1120],
            ccsds_index=[0, 1, 1],
            de_tag=_ticks([10, 5, 100]),
        )
        result = de_reassign_late_events(ds)

        np.testing.assert_array_equal(result["ccsds_index"].values, [0, 1, 0])
        # Both packets share esa_step_met, so event_met does not change
        np.testing.assert_array_equal(
            result["event_met"].values, ds["event_met"].values
        )

    def test_first_packet_of_step_at_start_drops_late_events(self, caplog):
        """With no preceding packet, impossible late DEs are dropped with a warning."""
        ds = self._dataset(
            esa_step_met=[1000, 1000],
            ccsds_met=[1060, 1120],
            ccsds_index=[0, 0, 1],
            de_tag=_ticks([5, 100, 110]),
        )
        with caplog.at_level("WARNING"):
            result = de_reassign_late_events(ds)

        np.testing.assert_array_equal(result["ccsds_index"].values, [0, 1])
        np.testing.assert_array_equal(
            result["event_met"].values, ds["event_met"].values[[0, 2]]
        )
        assert result.sizes["epoch"] == 2
        assert "SCI DE packet 0 (ccsds_met=1060) holds 1 DEs" in caplog.text

    @pytest.mark.parametrize(
        "next_step_met",
        [
            # One ESA step plus a spin and a half: not the adjacent step
            1000 + 8 * 15 + 22.5,
            # A missing ESA step
            1000 + 2 * 8 * 15,
            # Out of order
            990,
        ],
    )
    def test_non_adjacent_preceding_step_drops_late_events(self, caplog, next_step_met):
        """A preceding packet that is not one ESA step back is not used."""
        ds = self._dataset(
            esa_step_met=[1000, 1000, next_step_met, next_step_met],
            ccsds_met=[1060, 1120, 1560, 1620],
            ccsds_index=[0, 1, 2, 2, 3],
            de_tag=_ticks([10, 100, 5, 100, 100]),
        )
        with caplog.at_level("WARNING"):
            result = de_reassign_late_events(ds)

        np.testing.assert_array_equal(result["ccsds_index"].values, [0, 1, 2, 3])
        assert "SCI DE packet 2 (ccsds_met=1560)" in caplog.text

    def test_preceding_step_within_one_spin_is_used(self):
        """A preceding ESA step up to one nominal spin off 8 spins is used."""
        ds = self._dataset(
            esa_step_met=[1000, 1000 + 8 * 15 + 14],
            ccsds_met=[1120, 1180],
            ccsds_index=[0, 1, 1],
            de_tag=_ticks([10, 5, 100]),
        )
        result = de_reassign_late_events(ds)
        np.testing.assert_array_equal(result["ccsds_index"].values, [0, 1, 0])

    def test_threshold_boundaries_unchanged(self):
        """Tags at 30 s and 90 s do not make a packet mixed."""
        early_boundary = np.ceil(
            HiConstants.LATE_DE_EARLY_TAG_MAX_S / HiConstants.DE_CLOCK_TICK_S
        )
        late_boundary = np.floor(
            HiConstants.LATE_DE_LATE_TAG_MIN_S / HiConstants.DE_CLOCK_TICK_S
        )
        ds = self._dataset(
            esa_step_met=[1000, 1120, 1240],
            ccsds_met=[1120, 1180, 1300],
            ccsds_index=[0, 1, 1, 2, 2],
            de_tag=[100, early_boundary, _ticks(100), _ticks(5), late_boundary],
        )
        assert de_reassign_late_events(ds) is ds

    def test_fill_event_unchanged(self):
        """The single fill event of a pointing with no DEs is left alone."""
        ds = self._dataset(
            esa_step_met=[1000],
            ccsds_met=[1060],
            ccsds_index=[0],
            de_tag=[0],
        )
        ds["ccsds_index"].values[:] = 65535
        ds["de_tag"].values[:] = 65535
        ds["trigger_id"].values[:] = 0
        assert de_reassign_late_events(ds) is ds
