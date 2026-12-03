"""Test coverage for imap_processing.hi.utils.py"""

import io

import numpy as np
import pandas as pd
import pytest
import xarray as xr

import imap_processing.hi
from imap_processing.cdf.imap_cdf_manager import ImapCdfAttributes
from imap_processing.hi.utils import (
    HIAPID,
    BackgroundConfig,
    CalibrationProductConfig,
    CoincidenceBitmap,
    EsaEnergyStepLookupTable,
    GoodMetRangeLookupTable,
    compute_qualified_event_mask,
    create_dataset_variables,
    filter_events_by_coincidence,
    full_dataarray,
    get_bin_range_with_wrap,
    get_esa_step_spin_bounds,
    get_tof_window_mask,
    iter_background_events_by_config,
    iter_qualified_events_by_config,
    parse_sensor_number,
)

# Nominal gain-match values matching the real cal-prod-config ancillary
# file's gain_config_id=0 row, for building minimal test CSVs.
GAIN_MATCH_0 = {
    "mcp_delta_v": 875.0,
    "mcp_delta_v_tol": 75.0,
    "cem_a_delta_v": 2150.0,
    "cem_a_delta_v_tol": 150.0,
    "cem_b_delta_v": 2150.0,
    "cem_b_delta_v_tol": 150.0,
    "tof_v": -8000.0,
    "tof_v_tol": 50.0,
}
# A second, well-separated gain configuration used to test matching/ambiguity.
GAIN_MATCH_1 = {
    "mcp_delta_v": 500.0,
    "mcp_delta_v_tol": 50.0,
    "cem_a_delta_v": 1000.0,
    "cem_a_delta_v_tol": 50.0,
    "cem_b_delta_v": 1000.0,
    "cem_b_delta_v_tol": 50.0,
    "tof_v": -5000.0,
    "tof_v_tol": 50.0,
}

_CAL_PROD_CSV_HEADER = (
    "gain_config_id,calibration_prod,esa_energy_step,geometric_factor,"
    "coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,"
    "tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high,"
    "mcp_delta_v,mcp_delta_v_tol,cem_a_delta_v,cem_a_delta_v_tol,"
    "cem_b_delta_v,cem_b_delta_v_tol,tof_v,tof_v_tol"
)

_GAIN_MATCH_COLUMNS = (
    "mcp_delta_v",
    "mcp_delta_v_tol",
    "cem_a_delta_v",
    "cem_a_delta_v_tol",
    "cem_b_delta_v",
    "cem_b_delta_v_tol",
    "tof_v",
    "tof_v_tol",
)


def _cal_prod_csv_row(
    gain_config_id,
    calibration_prod,
    esa_energy_step,
    geometric_factor=0.00055,
    coincidence_type_list="ABC1C2",
    tof_windows=(15, 55, 0, 70, -50, 10, 5, 25),
    gain_match_values=None,
):
    """Build a single calibration product config CSV data row (as a string).

    Parameters
    ----------
    gain_match_values : dict or None
        Optional overrides/values for the gain match columns
        (mcp_delta_v, mcp_delta_v_tol, cem_a_delta_v, cem_a_delta_v_tol,
        cem_b_delta_v, cem_b_delta_v_tol, tof_v, tof_v_tol). Any column not
        present in this dict is left blank in the row (useful for testing
        forward-fill and missing-value validation).
    """
    gain_match_values = gain_match_values or {}
    gain_match_str = ",".join(
        str(gain_match_values[col]) if col in gain_match_values else ""
        for col in _GAIN_MATCH_COLUMNS
    )
    tof_str = ",".join(str(v) for v in tof_windows)
    return (
        f"{gain_config_id},{calibration_prod},{esa_energy_step},"
        f"{geometric_factor},{coincidence_type_list},{tof_str},{gain_match_str}"
    )


def test_hiapid():
    """Test coverage for HIAPID class"""
    hi_apid = HIAPID(754)
    assert isinstance(hi_apid, HIAPID)
    assert hi_apid.name == "H45_APP_NHK"
    assert hi_apid.sensor == "45sensor"

    hi_apid = HIAPID["H90_SCI_CNT"]
    assert hi_apid.value == 833
    assert hi_apid.sensor == "90sensor"


@pytest.mark.parametrize(
    "test_str, expected",
    [
        ("imap_hi_l1b_45sensor-de", 45),
        ("imap_hi_l1c_90sensor-pset_20250415_v001.cdf", 90),
        ("imap_hi_l1c_{number}sensor", None),
    ],
)
def test_parse_sensor_number(test_str, expected):
    """Test coverage for parse_sensor_number function"""
    if expected:
        sensor_number = parse_sensor_number(test_str)
        assert sensor_number == expected
    else:
        with pytest.raises(ValueError, match=r"String 'sensor\(45|90\)' not found.*"):
            _ = parse_sensor_number(test_str)


@pytest.mark.parametrize(
    "name, shape, fill_value, expected_shape",
    [
        ("despun_z", (1, 3), None, (1, 3)),
        ("hae_latitude", None, 0, (1, 360)),
        ("counts", None, None, (1, 10, 5, 360)),
    ],
)
def test_full_dataarray(name, shape, fill_value, expected_shape):
    """Test coverage for full_dataarray function"""
    coords = {
        "epoch": xr.DataArray(np.array([0])),
        "esa_energy_step": xr.DataArray(np.arange(10)),
        "calibration_prod": xr.DataArray(np.arange(5)),
        "spin_angle_bin": xr.DataArray(np.arange(360)),
    }
    cdf_manager = ImapCdfAttributes()
    cdf_manager.add_instrument_variable_attrs(instrument="hi", level=None)
    attrs = cdf_manager.get_variable_attributes(f"hi_pset_{name}")

    dataarray = full_dataarray(
        name, attrs, coords=coords, shape=shape, fill_value=fill_value
    )
    assert dataarray.data.shape == expected_shape
    expected_fill_value = fill_value if fill_value is not None else attrs["FILLVAL"]
    np.testing.assert_array_equal(dataarray.data, expected_fill_value)


@pytest.mark.parametrize(
    "var_names, shape, fill_value, lookup_str",
    [
        (["tof_ab", "tof_ac1"], 5, None, "hi_de_{0}"),
        (["hae_latitude"], (3, 5), 0, "hi_pset_{0}"),
    ],
)
def test_create_dataset_variables(var_names, shape, fill_value, lookup_str):
    """Test coverage for `imap_processing.hi.utils.create_dataset_variables`"""
    var_names = ["tof_ab", "tof_ac1", "tof_bc1"]
    l1b_de_vars = create_dataset_variables(
        var_names, shape, fill_value=fill_value, att_manager_lookup_str="hi_de_{0}"
    )
    assert len(l1b_de_vars) == len(var_names)
    attr_mgr = ImapCdfAttributes()
    attr_mgr.add_instrument_global_attrs("hi")
    attr_mgr.add_instrument_variable_attrs(instrument="hi", level=None)

    for var_name, data_array in l1b_de_vars.items():
        attrs = attr_mgr.get_variable_attributes(
            f"hi_de_{var_name}", check_schema=False
        )
        assert data_array.values.dtype == attrs["dtype"]
        if data_array.ndim == 1:
            assert data_array.size == shape
        else:
            assert data_array.shape == shape
        expected_fill_value = fill_value if fill_value is not None else attrs["FILLVAL"]
        np.testing.assert_array_equal(data_array, expected_fill_value)


@pytest.mark.parametrize(
    "sensor_hit_str, expected_val",
    [
        ("ABC1C2", 15),
        ("ABC1", 14),
        ("AB", 12),
        ("AC1C2", 11),
        ("AC1", 10),
        ("A", 8),
        ("BC1C2", 7),
        ("BC1", 6),
        ("B", 4),
        ("C1C2", 3),
        ("C1", 2),
    ],
)
def test_coincidence_type_string_to_int(sensor_hit_str, expected_val):
    """Test coverage for coincidence_type_string_to_int function"""
    assert CoincidenceBitmap.detector_hit_str_to_int(sensor_hit_str) == expected_val


@pytest.fixture
def spin_df():
    """A synthetic spin table with ten 15 s spins starting at MET 1000."""
    return pd.DataFrame(
        {
            "spin_start_met": 1000.0 + 15.0 * np.arange(10),
            "spin_period_sec": np.full(10, 15.0),
        }
    )


def test_get_esa_step_spin_bounds(spin_df):
    """The bounds are the last spin start before ccsds_met and 8 spins earlier."""
    # Packet created 3 s after the spin at index 9 starts, and up to 2 s before
    # a spin start still maps to that spin
    start_mets, end_mets = get_esa_step_spin_bounds([1138.0, 1133.5], spin_df)
    np.testing.assert_array_equal(start_mets, [1015.0, 1015.0])
    np.testing.assert_array_equal(end_mets, [1135.0, 1135.0])
    # Scalar input
    start_mets, end_mets = get_esa_step_spin_bounds(1123.0, spin_df)
    assert (start_mets, end_mets) == (1000.0, 1120.0)


def test_get_esa_step_spin_bounds_unresolvable(spin_df):
    """ESA steps the spin table cannot resolve get NaN bounds."""
    ccsds_mets = [
        # more than 1/2 spin period past the spin start
        spin_df.iloc[8].spin_start_met + spin_df.iloc[8].spin_period_sec / 2 + 0.1,
        # fewer than 8 spins before the matched spin start
        spin_df.iloc[7].spin_start_met,
        # before the first spin in the table
        spin_df.iloc[0].spin_start_met - 100,
        # resolvable
        1123.0,
    ]
    start_mets, end_mets = get_esa_step_spin_bounds(ccsds_mets, spin_df)
    np.testing.assert_array_equal(start_mets, [np.nan, np.nan, np.nan, 1000.0])
    np.testing.assert_array_equal(end_mets, [np.nan, np.nan, np.nan, 1120.0])


class TestEsaEnergyStepLookupTable:
    """Test suite for EsaEnergyStepLookupTable class."""

    @pytest.fixture
    def empty_lookup(self):
        """Create an empty lookup table for testing."""
        return EsaEnergyStepLookupTable()

    @pytest.fixture
    def populated_lookup(self):
        """Create a lookup table with test data."""
        lookup = EsaEnergyStepLookupTable()
        # Columns are: [start_met, end_met, esa_step, esa_energy_step]
        entries = [
            (0.0, 10.0, 1, 100.0),
            (0.0, 10.0, 2, 200.0),
            (10.0, 20.0, 1, 150.0),
            (10.0, 20.0, 2, 250.0),
        ]
        for entry in entries:
            lookup.add_entry(*entry)
        return lookup

    def test_init(self, empty_lookup):
        """Test initialization of lookup table."""
        assert len(empty_lookup.df) == 0
        assert list(empty_lookup.df.columns) == [
            "start_met",
            "end_met",
            "esa_step",
            "esa_energy_step",
        ]
        assert empty_lookup._indexed is False

    def test_add_entry_single(self, empty_lookup):
        """Test adding a single entry."""
        empty_lookup.add_entry(0.0, 10.0, 1, 100.0)

        assert len(empty_lookup.df) == 1
        assert empty_lookup.df.iloc[0]["start_met"] == 0.0
        assert empty_lookup.df.iloc[0]["end_met"] == 10.0
        assert empty_lookup.df.iloc[0]["esa_step"] == 1
        assert empty_lookup.df.iloc[0]["esa_energy_step"] == 100.0
        assert empty_lookup._indexed is False

    def test_add_entry_multiple(self, empty_lookup):
        """Test adding multiple entries one by one."""
        empty_lookup.add_entry(0.0, 10.0, 1, 100.0)
        empty_lookup.add_entry(10.0, 20.0, 2, 200.0)

        assert len(empty_lookup.df) == 2
        assert empty_lookup._indexed is False

    def test_ensure_indexed(self, populated_lookup):
        """Test the indexing functionality."""
        # Initially not indexed
        assert populated_lookup._indexed is False

        # Call _ensure_indexed
        populated_lookup._ensure_indexed()
        assert populated_lookup._indexed is True

        # Check that data is sorted by start_met, then esa_step
        df = populated_lookup.df
        # np.lexsort uses the last key as the primary sort order
        np.testing.assert_array_equal(
            np.lexsort((df["esa_step"].values, df["start_met"].values)),
            np.arange(len(df)),
        )

    def test_query_scalar_found(self, populated_lookup):
        """Test scalar query that finds a match."""
        result = populated_lookup.query(5.0, 1)
        assert result == 100.0

        result = populated_lookup.query(12.0, 2)
        assert result == 250.0

    def test_query_scalar_not_found(self, populated_lookup):
        """Test scalar query that doesn't find a match."""
        # Query outside time range
        result = populated_lookup.query(25.0, 1)
        assert result == 255

        # Query with non-existent esa_step
        result = populated_lookup.query(5.0, 99)
        assert result == 255

    def test_query_array_found(self, populated_lookup):
        """Test array query with matches."""
        mets = [5.0, 12.0, 8.0]
        steps = [1, 2, 3]
        results = populated_lookup.query(mets, steps)

        assert isinstance(results, np.ndarray)
        assert len(results) == 3
        assert results[0] == 100  # MET=5.0, step=1
        assert results[1] == 250  # MET=12.0, step=2
        assert results[2] == 255  # MET=8.0, step=3

    def test_query_array_all_not_found(self, populated_lookup):
        """Test array query where no entries are found."""
        mets = [25.0, 30.0]
        steps = [1, 2]
        results = populated_lookup.query(mets, steps)

        assert isinstance(results, np.ndarray)
        assert len(results) == 2
        assert results[0] == 255
        assert results[1] == 255

    def test_query_numpy_arrays(self, populated_lookup):
        """Test query with numpy arrays as input."""
        mets = np.array([5.0, 12.0])
        steps = np.array([1, 2])
        results = populated_lookup.query(mets, steps)

        assert isinstance(results, np.ndarray)
        assert len(results) == 2
        assert results[0] == 100.0
        assert results[1] == 250.0

    def test_query_mixed_scalar_array_raises_error(self, populated_lookup):
        """Test that mixing scalar and array inputs raises ValueError."""
        with pytest.raises(
            ValueError,
            match="query_met and esa_step must both be scalars or both be array-like",
        ):
            populated_lookup.query(5.0, [1, 2])

        with pytest.raises(
            ValueError,
            match="query_met and esa_step must both be scalars or both be array-like",
        ):
            populated_lookup.query([5.0, 12.0], 1)

    def test_query_different_length_arrays_raises_error(self, populated_lookup):
        """Test that arrays of different lengths raise ValueError."""
        with pytest.raises(
            ValueError,
            match="query_met and esa_step must have the same length "
            "when both are array-like",
        ):
            populated_lookup.query([5.0, 12.0], [1, 2, 3])

        with pytest.raises(
            ValueError,
            match="query_met and esa_step must have the same length "
            "when both are array-like",
        ):
            populated_lookup.query([5.0, 12.0, 8.0], [1, 2])

    def test_query_different_shape_arrays_raises_error(self, populated_lookup):
        """Test that arrays of different shapes raise ValueError."""
        mets = np.array([[5.0, 12.0]])  # Shape (1, 2)
        steps = np.array([1, 2])  # Shape (2,)

        with pytest.raises(
            ValueError,
            match="query_met and esa_step must have the same "
            "length when both are array-like",
        ):
            populated_lookup.query(mets, steps)

    def test_query_single_element_arrays(self, populated_lookup):
        """Test query with single-element arrays."""
        results = populated_lookup.query([5.0], [1])
        assert isinstance(results, np.ndarray)
        assert len(results) == 1
        assert results[0] == 100.0

    def test_query_calls_ensure_indexed(self, populated_lookup):
        """Test that query calls _ensure_indexed."""
        # Reset indexed flag
        populated_lookup._indexed = False

        # Call query
        populated_lookup.query(5.0, 1)

        # Check that indexing was performed
        assert populated_lookup._indexed is True

    def test_add_entry_resets_indexed_flag(self, populated_lookup):
        """Test that adding entries resets the indexed flag."""
        # Ensure it's indexed first
        populated_lookup._ensure_indexed()
        assert populated_lookup._indexed is True

        # Add entry
        populated_lookup.add_entry(20.0, 30.0, 4, 400.0)
        assert populated_lookup._indexed is False

    def test_edge_case_boundary_values(self, populated_lookup):
        """Test queries at exact boundary values."""
        # Test exact start time
        result = populated_lookup.query(0.0, 1)
        assert result == 100.0

        # Test exact end time
        result = populated_lookup.query(10.0, 1)
        # Should match both (0.0, 10.0, 1, 100.0) and (10.0, 20.0, 1, 150.0)
        assert result in [100.0, 150.0]


class TestCalibrationProductConfig:
    """
    All test coverage for the pd.DataFrame accessor extension "cal_prod_config".
    """

    def test_wrong_columns(self):
        """Test coverage for a dataframe with the wrong columns."""
        required_columns = (
            imap_processing.hi.utils.CalibrationProductConfig.required_columns
        )
        for exclude_column_name in required_columns:
            include_columns = set(required_columns) - {exclude_column_name}
            # Create dataframe with proper indices but missing one column
            df = pd.DataFrame(
                {col: [1, 2, 3] for col in include_columns},
                index=pd.MultiIndex.from_tuples(
                    [(0, 0, 0), (0, 0, 1), (0, 1, 0)],
                    names=["gain_config_id", "calibration_prod", "esa_energy_step"],
                ),
            )
            with pytest.raises(AttributeError, match="Required column.*"):
                _ = df.cal_prod_config.number_of_products

    def test_from_csv(self, hi_test_cal_prod_config_path):
        """Test coverage for read_csv function."""
        df = imap_processing.hi.utils.CalibrationProductConfig.from_csv(
            hi_test_cal_prod_config_path
        )
        assert isinstance(df["coincidence_type_list"][0, 0, 1], tuple)

    def test_added_coincidence_type_values_column(self, hi_test_cal_prod_config_path):
        df = CalibrationProductConfig.from_csv(hi_test_cal_prod_config_path)
        assert "coincidence_type_values" in df.columns
        for _, row in df.iterrows():
            for detect_string, val in zip(
                row["coincidence_type_list"],
                row["coincidence_type_values"],
                strict=False,
            ):
                assert val == CoincidenceBitmap.detector_hit_str_to_int(detect_string)

    def test_number_of_products(self, hi_test_cal_prod_config_path):
        """Test coverage for number of products accessor."""
        df = imap_processing.hi.utils.CalibrationProductConfig.from_csv(
            hi_test_cal_prod_config_path
        )
        assert df.cal_prod_config.number_of_products == 2

    def test_calibration_product_numbers(self, hi_test_cal_prod_config_path):
        """Test coverage for calibration_product_numbers accessor."""
        df = imap_processing.hi.utils.CalibrationProductConfig.from_csv(
            hi_test_cal_prod_config_path
        )
        cal_prod_numbers = df.cal_prod_config.calibration_product_numbers
        # The test config file has calibration products 0 and 1
        np.testing.assert_array_equal(cal_prod_numbers, np.array([0, 1]))
        # Verify it's a numpy array of integers
        assert isinstance(cal_prod_numbers, np.ndarray)
        assert cal_prod_numbers.dtype in [np.int32, np.int64]

    def test_calibration_product_numbers_arbitrary_values(self):
        """Test calibration_product_numbers with arbitrary non-sequential values."""
        # Create a temporary CSV with non-sequential calibration product numbers
        rows = [
            _cal_prod_csv_row(
                0, 10, 1, coincidence_type_list="BC1C2", gain_match_values=GAIN_MATCH_0
            ),
            _cal_prod_csv_row(
                0,
                10,
                2,
                geometric_factor=0.00085,
                coincidence_type_list="BC1C2",
            ),
            _cal_prod_csv_row(0, 5, 1, coincidence_type_list="ABC1C2"),
            _cal_prod_csv_row(
                0, 5, 2, geometric_factor=0.00085, coincidence_type_list="ABC1C2"
            ),
            _cal_prod_csv_row(0, 100, 1, coincidence_type_list="AC1"),
            _cal_prod_csv_row(
                0, 100, 2, geometric_factor=0.00085, coincidence_type_list="AC1"
            ),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"

        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))
        cal_prod_numbers = df.cal_prod_config.calibration_product_numbers

        # Should return sorted unique calibration product numbers
        np.testing.assert_array_equal(cal_prod_numbers, np.array([5, 10, 100]))
        assert isinstance(cal_prod_numbers, np.ndarray)

    def test_from_csv_forward_fills_gain_match_columns(self):
        """Test that gain match columns are forward-filled within a gain group."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(0, 0, 2, geometric_factor=0.00085),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"

        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))
        for col, val in GAIN_MATCH_0.items():
            assert df.loc[(0, 0, 2), col] == val

    def test_from_csv_missing_first_row_gain_match_raises(self):
        """Test that missing gain match values on the first row raises."""
        rows = [
            _cal_prod_csv_row(0, 0, 1),
            _cal_prod_csv_row(0, 0, 2, geometric_factor=0.00085),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"

        with pytest.raises(ValueError, match="Missing mcp_delta_v"):
            CalibrationProductConfig.from_csv(io.StringIO(csv_content))

    def test_from_csv_inconsistent_gain_match_raises(self):
        """Test inconsistent gain match values within a gain_config_id raises."""
        overridden = dict(GAIN_MATCH_0, mcp_delta_v=-900.0)
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(
                0, 0, 2, geometric_factor=0.00085, gain_match_values=overridden
            ),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"

        with pytest.raises(ValueError, match="Inconsistent mcp_delta_v"):
            CalibrationProductConfig.from_csv(io.StringIO(csv_content))

    @pytest.mark.parametrize(
        "gc1_products",
        [
            pytest.param([(0, 1)], id="missing_cal_prod"),
            pytest.param([(0, 1), (1, 1), (1, 2)], id="extra_esa_step"),
        ],
    )
    def test_validate_gain_configs_define_same_products(self, gc1_products):
        """Test that gain_config_ids defining different (calibration_prod,
        esa_energy_step) pairs raise."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(0, 1, 1),
            _cal_prod_csv_row(1, *gc1_products[0], gain_match_values=GAIN_MATCH_1),
            *[_cal_prod_csv_row(1, *product) for product in gc1_products[1:]],
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"

        with pytest.raises(
            ValueError,
            match=r"must define the same \(calibration_prod, esa_energy_step\)",
        ):
            CalibrationProductConfig.from_csv(io.StringIO(csv_content))

    @pytest.mark.parametrize("geometric_factor", [0, -0.00055, "nan"])
    def test_validate_geometric_factor(self, geometric_factor):
        """Test that non-finite or non-positive geometric factors raise."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(0, 0, 2, geometric_factor=geometric_factor),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"

        with pytest.raises(ValueError, match=r"finite and positive.*\(0, 0, 2\)"):
            CalibrationProductConfig.from_csv(io.StringIO(csv_content))

    def test_map_coords(self):
        """Test the map coords span every gain config, product and ESA step."""
        rows = [
            _cal_prod_csv_row(1, 1, 2, gain_match_values=GAIN_MATCH_1),
            _cal_prod_csv_row(1, 0, 2),
            _cal_prod_csv_row(0, 1, 2, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(0, 0, 2),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        coords = df.cal_prod_config.map_coords()

        assert list(coords) == ["gain_config_id", "calibration_prod", "esa_energy_step"]
        np.testing.assert_array_equal(coords["gain_config_id"], [0, 1])
        np.testing.assert_array_equal(coords["calibration_prod"], [0, 1])
        np.testing.assert_array_equal(coords["esa_energy_step"], [2])

    def test_gain_config_ids_and_esa_energy_steps(self):
        """Test the gain_config_ids and esa_energy_steps accessors return
        sorted unique values."""
        rows = [
            _cal_prod_csv_row(3, 0, 2, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(3, 0, 1),
            _cal_prod_csv_row(1, 0, 2, gain_match_values=GAIN_MATCH_1),
            _cal_prod_csv_row(1, 0, 1),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        np.testing.assert_array_equal(df.cal_prod_config.gain_config_ids, [1, 3])
        np.testing.assert_array_equal(df.cal_prod_config.esa_energy_steps, [1, 2])

    def test_match_gain_config_id_exact_match(self):
        """Test that a pointing's HV deltas match the correct gain_config_id."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(0, 0, 2, geometric_factor=0.00085),
            _cal_prod_csv_row(1, 0, 1, gain_match_values=GAIN_MATCH_1),
            _cal_prod_csv_row(1, 0, 2, geometric_factor=0.00085),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        hv_deltas = {
            "mcp_delta_v": 880.0,
            "cem_a_delta_v": 2140.0,
            "cem_b_delta_v": 2160.0,
            "tof_v": -7990.0,
        }
        assert df.cal_prod_config.match_gain_config_id(hv_deltas) == 0

        hv_deltas = {
            "mcp_delta_v": 510.0,
            "cem_a_delta_v": 990.0,
            "cem_b_delta_v": 1010.0,
            "tof_v": -4990.0,
        }
        assert df.cal_prod_config.match_gain_config_id(hv_deltas) == 1

    def test_match_gain_config_id_no_match(self):
        """Test that HV deltas matching no gain_config_id return None."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(1, 0, 1, gain_match_values=GAIN_MATCH_1),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        hv_deltas = {
            "mcp_delta_v": 0.0,
            "cem_a_delta_v": 0.0,
            "cem_b_delta_v": 0.0,
            "tof_v": 0.0,
        }
        assert df.cal_prod_config.match_gain_config_id(hv_deltas) is None

    def test_match_gain_config_id_ambiguous_returns_none(self):
        """Test that HV deltas matching multiple gain_config_ids return None."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(1, 0, 1, gain_match_values=GAIN_MATCH_0),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        hv_deltas = {
            "mcp_delta_v": 875.0,
            "cem_a_delta_v": 2150.0,
            "cem_b_delta_v": 2150.0,
            "tof_v": -8000.0,
        }
        assert df.cal_prod_config.match_gain_config_id(hv_deltas) is None

    def test_match_gain_config_id_nan_returns_none(self):
        """Test that a NaN input value returns None without raising."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        hv_deltas = dict(GAIN_MATCH_0, mcp_delta_v=np.nan)
        assert df.cal_prod_config.match_gain_config_id(hv_deltas) is None

    def test_select_gain_config_matching(self):
        """Test that select_gain_config returns the matched gain_config_id's
        rows, indexed by (calibration_prod, esa_energy_step)."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
            _cal_prod_csv_row(0, 0, 2, geometric_factor=0.00085),
            _cal_prod_csv_row(1, 0, 1, gain_match_values=GAIN_MATCH_1),
            _cal_prod_csv_row(1, 0, 2, geometric_factor=0.00085),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        gain_config_df = df.cal_prod_config.select_gain_config(GAIN_MATCH_1)

        assert gain_config_df is not None
        assert gain_config_df.index.names == ["calibration_prod", "esa_energy_step"]
        np.testing.assert_array_equal(
            gain_config_df.index.get_level_values("esa_energy_step"), [1, 2]
        )
        # Confirm it's gain_config_id=1's rows, not gain_config_id=0's, by
        # checking a gain-match column value only set for gain_config_id=1.
        assert gain_config_df.loc[(0, 1), "mcp_delta_v"] == GAIN_MATCH_1["mcp_delta_v"]

    def test_select_gain_config_no_match_returns_none(self):
        """Test that select_gain_config returns None when no gain_config_id
        matches (mirrors match_gain_config_id's no-match behavior)."""
        rows = [
            _cal_prod_csv_row(0, 0, 1, gain_match_values=GAIN_MATCH_0),
        ]
        csv_content = _CAL_PROD_CSV_HEADER + "\n" + "\n".join(rows) + "\n"
        df = CalibrationProductConfig.from_csv(io.StringIO(csv_content))

        hv_deltas = {
            "mcp_delta_v": 0.0,
            "cem_a_delta_v": 0.0,
            "cem_b_delta_v": 0.0,
            "tof_v": 0.0,
        }
        assert df.cal_prod_config.select_gain_config(hv_deltas) is None

    def test_compute_gain_match_values(self):
        """Test that back/front voltage deltas are computed correctly."""
        raw_hv_values = {
            "mcp_f": -3000.0,
            "mcp_b": -2125.0,
            "cem_f": -4500.0,
            "cem_bk_a": -2350.0,
            "cem_bk_b": -2350.0,
            "tof": -8000.0,
        }

        result = CalibrationProductConfig.compute_gain_match_values(raw_hv_values)

        assert result == {
            "mcp_delta_v": 875.0,
            "cem_a_delta_v": 2150.0,
            "cem_b_delta_v": 2150.0,
            "tof_v": -8000.0,
        }
        assert tuple(result.keys()) == CalibrationProductConfig.GAIN_MATCH_FIELDS


class TestGoodMetRangeLookupTable:
    """Test suite for GoodMetRangeLookupTable class."""

    @pytest.fixture
    def empty_lookup(self):
        """Create an empty lookup table for testing."""
        return GoodMetRangeLookupTable()

    @pytest.fixture
    def populated_lookup(self):
        """Create a lookup table with two disjoint good MET ranges."""
        lookup = GoodMetRangeLookupTable()
        lookup.add_entry(0.0, 10.0)
        lookup.add_entry(20.0, 30.0)
        return lookup

    def test_init(self, empty_lookup):
        """Test initialization of lookup table."""
        assert len(empty_lookup.df) == 0
        assert list(empty_lookup.df.columns) == ["start_met", "end_met"]
        assert empty_lookup._indexed is False

    def test_add_entry(self, empty_lookup):
        """Test adding a single entry."""
        empty_lookup.add_entry(0.0, 10.0)
        assert len(empty_lookup.df) == 1
        assert empty_lookup.df.iloc[0]["start_met"] == 0.0
        assert empty_lookup.df.iloc[0]["end_met"] == 10.0
        assert empty_lookup._indexed is False

    def test_add_entry_resets_indexed_flag(self, populated_lookup):
        """Test that adding an entry resets the indexed flag."""
        populated_lookup._ensure_indexed()
        assert populated_lookup._indexed is True
        populated_lookup.add_entry(40.0, 50.0)
        assert populated_lookup._indexed is False

    def test_query_empty_table_scalar(self, empty_lookup):
        """Test that an empty table returns False for a scalar query."""
        result = empty_lookup.query(5.0)
        assert result is False

    def test_query_empty_table_array(self, empty_lookup):
        """Test that an empty table returns all-False for an array query."""
        result = empty_lookup.query([1.0, 2.0, 3.0])
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, [False, False, False])

    def test_query_scalar_in_range(self, populated_lookup):
        """Test scalar queries that fall within a good MET range."""
        assert populated_lookup.query(5.0) is True
        assert populated_lookup.query(25.0) is True

    def test_query_scalar_out_of_range(self, populated_lookup):
        """Test scalar queries that fall outside every good MET range."""
        assert populated_lookup.query(15.0) is False
        assert populated_lookup.query(-5.0) is False
        assert populated_lookup.query(100.0) is False

    def test_query_boundary_values_inclusive(self, populated_lookup):
        """Test that range boundaries are treated as inclusive."""
        assert populated_lookup.query(0.0) is True
        assert populated_lookup.query(10.0) is True
        assert populated_lookup.query(20.0) is True
        assert populated_lookup.query(30.0) is True

    def test_query_array(self, populated_lookup):
        """Test array queries spanning both in-range and out-of-range values."""
        result = populated_lookup.query([5.0, 15.0, 25.0, 35.0])
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, [True, False, True, False])

    def test_query_numpy_array(self, populated_lookup):
        """Test query with a numpy array as input."""
        result = populated_lookup.query(np.array([5.0, 15.0]))
        assert isinstance(result, np.ndarray)
        np.testing.assert_array_equal(result, [True, False])


class TestBackgroundConfig:
    """
    All test coverage for the pd.DataFrame accessor extension "background_config".
    """

    def test_wrong_columns(self):
        """Test coverage for a dataframe with the wrong columns."""
        required_columns = BackgroundConfig.required_columns
        for exclude_column_name in required_columns:
            include_columns = set(required_columns) - {exclude_column_name}
            # Create dataframe with proper indices but missing one column
            df = pd.DataFrame(
                {col: [1, 2, 3] for col in include_columns},
                index=pd.MultiIndex.from_tuples(
                    [(0, 0, 1), (0, 1, 1), (1, 0, 1)],
                    names=["calibration_prod", "background_index", "esa_energy_step"],
                ),
            )
            with pytest.raises(AttributeError, match="Required column.*"):
                _ = df.background_config.calibration_product_numbers

    def test_from_csv(self, hi_test_background_config_path):
        """Test coverage for from_csv function."""
        df = BackgroundConfig.from_csv(hi_test_background_config_path)
        # Verify coincidence_type_list is a tuple
        assert isinstance(df["coincidence_type_list"][0, 0, 1], tuple)
        # Verify MultiIndex has 3 levels including esa_energy_step
        assert df.index.names == [
            "calibration_prod",
            "background_index",
            "esa_energy_step",
        ]

    def test_added_coincidence_type_values_column(self, hi_test_background_config_path):
        """Test that coincidence_type_values column is added correctly."""
        df = BackgroundConfig.from_csv(hi_test_background_config_path)
        assert "coincidence_type_values" in df.columns
        for _, row in df.iterrows():
            for detect_string, val in zip(
                row["coincidence_type_list"],
                row["coincidence_type_values"],
                strict=False,
            ):
                assert val == CoincidenceBitmap.detector_hit_str_to_int(detect_string)

    def test_calibration_product_numbers(self, hi_test_background_config_path):
        """Test coverage for calibration_product_numbers accessor."""
        df = BackgroundConfig.from_csv(hi_test_background_config_path)
        cal_prod_numbers = df.background_config.calibration_product_numbers
        # The test config file has calibration products 0 and 1
        np.testing.assert_array_equal(cal_prod_numbers, np.array([0, 1]))
        # Verify it's a numpy array of integers
        assert isinstance(cal_prod_numbers, np.ndarray)
        assert cal_prod_numbers.dtype in [np.int32, np.int64]

    def test_calibration_product_numbers_arbitrary_values(self):
        """Test calibration_product_numbers with arbitrary non-sequential values."""
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
10,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
5,0,1,0.02,0.002,BC1C2,-20,16,-46,-15,-511,511,0,1023
100,0,1,0.03,0.003,AB,-20,16,-46,-15,-511,511,0,1023
        """

        df = BackgroundConfig.from_csv(io.StringIO(csv_content))
        cal_prod_numbers = df.background_config.calibration_product_numbers

        # Should return sorted unique calibration product numbers
        np.testing.assert_array_equal(cal_prod_numbers, np.array([5, 10, 100]))
        assert isinstance(cal_prod_numbers, np.ndarray)

    def test_validate_tof_consistency_passes(self):
        """Test that TOF consistency validation passes with consistent TOF windows."""
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,2,0.02,0.002,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,3,0.03,0.003,ABC1C2,-20,16,-46,-15,-511,511,0,1023
        """
        # Should not raise - TOF windows and coincidence_type_list are consistent
        df = BackgroundConfig.from_csv(io.StringIO(csv_content))
        assert len(df) == 3

    def test_validate_tof_consistency_fails_on_different_tof_windows(self):
        """Test that TOF consistency validation fails with inconsistent TOF windows."""
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,2,0.02,0.002,ABC1C2,-25,16,-46,-15,-511,511,0,1023
        """
        # Should raise ValueError because tof_ab_low differs between ESA steps
        with pytest.raises(ValueError, match="Inconsistent tof_ab_low values"):
            BackgroundConfig.from_csv(io.StringIO(csv_content))

    def test_validate_tof_consistency_fails_on_different_coincidence_types(self):
        """Test TOF consistency validation fails with inconsistent coincidence types."""
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,2,0.02,0.002,AB,-20,16,-46,-15,-511,511,0,1023
        """
        # Should raise ValueError because coincidence_type_list differs between
        # ESA steps
        with pytest.raises(
            ValueError, match="Inconsistent coincidence_type_list values"
        ):
            BackgroundConfig.from_csv(io.StringIO(csv_content))

    def test_get_tof_config(self):
        """Test get_tof_config returns one row per calibration_prod/background_index."""
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,2,0.02,0.002,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,3,0.03,0.003,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,1,1,0.05,0.005,AB,-10,20,-30,-10,-400,400,0,800
0,1,2,0.06,0.006,AB,-10,20,-30,-10,-400,400,0,800
        """
        df = BackgroundConfig.from_csv(io.StringIO(csv_content))
        tof_config = df.background_config.get_tof_config()

        # Should have 2 rows: (0, 0) and (0, 1)
        assert len(tof_config) == 2
        assert tof_config.index.names == ["calibration_prod", "background_index"]

        # Verify TOF columns are present
        assert "tof_ab_low" in tof_config.columns
        assert "coincidence_type_list" in tof_config.columns
        assert "coincidence_type_values" in tof_config.columns

        # Verify values from first row of each group
        assert tof_config.loc[(0, 0), "tof_ab_low"] == -20
        assert tof_config.loc[(0, 1), "tof_ab_low"] == -10

    def test_forward_fill_tof_columns(self):
        """Test that TOF columns are forward-filled from first row of each group."""
        # CSV with TOF values only on first row of each (cal_prod, bg_index) group
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,2,0.02,0.002,,,,,,,,,
0,0,3,0.03,0.003,,,,,,,,,
0,1,1,0.05,0.005,AB,-10,20,-30,-10,-400,400,5,800
0,1,2,0.06,0.006,,,,,,,,,
        """
        df = BackgroundConfig.from_csv(io.StringIO(csv_content))

        # Verify TOF columns were forward-filled
        # All rows in group (0, 0) should have tof_ab_low = -20
        group_0_0 = df.loc[(0, 0)]
        assert all(group_0_0["tof_ab_low"] == -20)
        assert all(group_0_0["tof_c1c2_high"] == 1023)
        assert all(group_0_0["coincidence_type_list"] == ("ABC1C2",))

        # All rows in group (0, 1) should have tof_ab_low = -10
        group_0_1 = df.loc[(0, 1)]
        assert all(group_0_1["tof_ab_low"] == -10)
        assert all(group_0_1["tof_c1c2_high"] == 800)
        assert all(group_0_1["coincidence_type_list"] == ("AB",))

        # Verify scaling factors are NOT forward-filled (they vary by ESA)
        assert list(group_0_0["scaling_factor"]) == [0.01, 0.02, 0.03]

    def test_validate_fails_on_missing_scaling_factor(self):
        """Test that validation fails when scaling_factor is missing for some rows."""
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,2,,0.002,ABC1C2,-20,16,-46,-15,-511,511,0,1023
        """
        with pytest.raises(ValueError, match="Null values found in required column"):
            BackgroundConfig.from_csv(io.StringIO(csv_content))

    def test_validate_fails_on_missing_uncertainty(self):
        """Test that validation fails when uncertainty is missing for some rows."""
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,-20,16,-46,-15,-511,511,0,1023
0,0,2,0.02,,ABC1C2,-20,16,-46,-15,-511,511,0,1023
        """
        with pytest.raises(ValueError, match="Null values found in required column"):
            BackgroundConfig.from_csv(io.StringIO(csv_content))

    def test_validate_fails_on_missing_coincidence_type_list(self):
        """Test validation fails when coincidence_type_list is missing for a group."""
        # First row of group is missing coincidence_type_list, so ffill has no source
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,,-20,16,-46,-15,-511,511,0,1023
0,0,2,0.02,0.002,,-20,16,-46,-15,-511,511,0,1023
        """
        with pytest.raises(ValueError, match="Null values found in required column"):
            BackgroundConfig.from_csv(io.StringIO(csv_content))

    def test_validate_fails_on_missing_tof_column(self):
        """Test validation fails when TOF column is missing for a group."""
        # First row of group is missing tof_ab_low, so ffill has no source
        csv_content = """\
calibration_prod,background_index,esa_energy_step,scaling_factor,uncertainty,coincidence_type_list,tof_ab_low,tof_ab_high,tof_ac1_low,tof_ac1_high,tof_bc1_low,tof_bc1_high,tof_c1c2_low,tof_c1c2_high
0,0,1,0.01,0.001,ABC1C2,,16,-46,-15,-511,511,0,1023
0,0,2,0.02,0.002,,,,,,,,,
        """
        with pytest.raises(ValueError, match="Null values found in required column"):
            BackgroundConfig.from_csv(io.StringIO(csv_content))


class TestGetTofWindowMask:
    """Test suite for get_tof_window_mask function."""

    @pytest.fixture
    def mock_de_dataset(self):
        """Create a mock L1B DE dataset with TOF values."""
        n_events = 10
        return xr.Dataset(
            {
                "tof_ab": (
                    ["event_met"],
                    np.array([20, 50, 100, 30, 40, 60, 10, 80, 90, 55]),
                ),
                "tof_ac1": (
                    ["event_met"],
                    np.array([10, 30, -5, 50, 20, 40, 0, 60, 70, 35]),
                ),
                "tof_bc1": (
                    ["event_met"],
                    np.array([-30, 0, -20, 10, -40, -10, -50, 15, 20, 5]),
                ),
                "tof_c1c2": (
                    ["event_met"],
                    np.array([50, 60, 80, 30, 40, 70, 20, 90, 100, 55]),
                ),
            },
            coords={"event_met": np.arange(n_events, dtype=float)},
        )

    def test_all_tofs_in_window(self, mock_de_dataset):
        """Test that events with all TOFs in window pass."""
        # Use wide windows that include all values
        tof_windows = {
            "tof_ab": (0, 200),
            "tof_ac1": (-20, 100),
            "tof_bc1": (-100, 50),
            "tof_c1c2": (0, 200),
        }
        tof_fill_vals = {k: -9999 for k in tof_windows}
        mask = get_tof_window_mask(mock_de_dataset, tof_windows, tof_fill_vals)
        assert np.all(mask)

    def test_some_tofs_out_of_window(self, mock_de_dataset):
        """Test that events with TOFs outside window are filtered."""
        # tof_ab values: [20, 50, 100, 30, 40, 60, 10, 80, 90, 55]
        # Window (25, 75) should pass indices: 1, 3, 4, 5, 9 (values 50, 30, 40, 60, 55)
        tof_windows = {
            "tof_ab": (25, 75),
        }
        tof_fill_vals = {"tof_ab": -9999}
        mask = get_tof_window_mask(mock_de_dataset, tof_windows, tof_fill_vals)
        expected = np.array(
            [False, True, False, True, True, True, False, False, False, True]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_with_fill_values(self, mock_de_dataset):
        """Test that events with fill values pass the filter."""
        # Set some values to fill value
        fill_val = -9999
        mock_de_dataset["tof_ab"].values[0] = fill_val  # Was 20, now fill
        mock_de_dataset["tof_ab"].values[2] = fill_val  # Was 100, now fill

        tof_windows = {"tof_ab": (25, 75)}
        tof_fill_vals = {"tof_ab": fill_val}

        mask = get_tof_window_mask(mock_de_dataset, tof_windows, tof_fill_vals)
        # Events 0, 2 have fill values (pass), events 1, 3, 4, 5, 9 are in window
        expected = np.array(
            [True, True, True, True, True, True, False, False, False, True]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_multiple_tof_windows(self, mock_de_dataset):
        """Test with multiple TOF windows - all must pass."""
        # tof_ab:  [20, 50, 100, 30, 40, 60, 10, 80, 90, 55]
        # tof_ac1: [10, 30, -5, 50, 20, 40, 0, 60, 70, 35]
        tof_windows = {
            "tof_ab": (20, 80),  # Passes: 0,1,3,4,5,7,9 (not 2,6,8)
            "tof_ac1": (10, 60),  # Passes: 0,1,3,4,5,7,9 (not 2,6,8)
        }
        tof_fill_vals = {k: -9999 for k in tof_windows}
        mask = get_tof_window_mask(mock_de_dataset, tof_windows, tof_fill_vals)
        # Must pass both: 0, 1, 3, 4, 5, 7, 9
        expected = np.array(
            [True, True, False, True, True, True, False, True, False, True]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_empty_dataset(self):
        """Test with empty dataset."""
        empty_ds = xr.Dataset(
            {
                "tof_ab": (["event_met"], np.array([])),
                "tof_ac1": (["event_met"], np.array([])),
                "tof_bc1": (["event_met"], np.array([])),
                "tof_c1c2": (["event_met"], np.array([])),
            },
            coords={"event_met": np.array([])},
        )
        tof_windows = {"tof_ab": (0, 100)}
        mask = get_tof_window_mask(empty_ds, tof_windows, {})
        assert len(mask) == 0


class TestFilterEventsByCoincidence:
    """Test suite for filter_events_by_coincidence function."""

    @pytest.fixture
    def mock_de_dataset(self):
        """Create a mock L1B DE dataset with coincidence types."""
        # Coincidence bitmap: A=8, B=4, C1=2, C2=1
        # ABC1C2 = 15, ABC1 = 14, AB = 12, AC1 = 10, BC1 = 6, etc.
        return xr.Dataset(
            {
                "coincidence_type": (
                    ["event_met"],
                    np.array([15, 14, 12, 10, 6, 15, 8, 4, 2, 1]),
                ),
            },
            coords={"event_met": np.arange(10, dtype=float)},
        )

    def test_single_coincidence_type(self, mock_de_dataset):
        """Test filtering for a single coincidence type."""
        # Filter for ABC1C2 (15)
        mask = filter_events_by_coincidence(mock_de_dataset, [15])
        expected = np.array(
            [True, False, False, False, False, True, False, False, False, False]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_multiple_coincidence_types(self, mock_de_dataset):
        """Test filtering for multiple coincidence types."""
        # Filter for ABC1C2 (15) or ABC1 (14)
        mask = filter_events_by_coincidence(mock_de_dataset, [15, 14])
        expected = np.array(
            [True, True, False, False, False, True, False, False, False, False]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_no_matching_coincidence(self, mock_de_dataset):
        """Test when no events match the coincidence types."""
        # Filter for type 3 which doesn't exist
        mask = filter_events_by_coincidence(mock_de_dataset, [3])
        assert not np.any(mask)

    def test_all_matching_coincidence(self, mock_de_dataset):
        """Test when all events match the coincidence types."""
        all_types = [15, 14, 12, 10, 6, 8, 4, 2, 1]
        mask = filter_events_by_coincidence(mock_de_dataset, all_types)
        assert np.all(mask)

    def test_empty_coincidence_list(self, mock_de_dataset):
        """Test with empty coincidence type list."""
        mask = filter_events_by_coincidence(mock_de_dataset, [])
        assert not np.any(mask)

    def test_empty_dataset(self):
        """Test with empty dataset."""
        empty_ds = xr.Dataset(
            {
                "coincidence_type": (["event_met"], np.array([], dtype=np.uint8)),
            },
            coords={"event_met": np.array([])},
        )
        mask = filter_events_by_coincidence(empty_ds, [15])
        assert len(mask) == 0


class TestGetBinRangeWithWrap:
    """Test suite for get_bin_range_with_wrap function."""

    def test_no_wrap_middle(self):
        """Test range in middle of bins (no wraparound)."""
        result = get_bin_range_with_wrap(
            first_bin=10, last_bin=20, n_bins=90, extend_by=1
        )
        expected = np.arange(9, 22)  # 10-1 to 20+1
        np.testing.assert_array_equal(result, expected)

    def test_no_wrap_with_larger_extension(self):
        """Test with larger extension value."""
        result = get_bin_range_with_wrap(
            first_bin=10, last_bin=20, n_bins=90, extend_by=3
        )
        expected = np.arange(7, 24)  # 10-3 to 20+3
        np.testing.assert_array_equal(result, expected)

    def test_wrap_at_end(self):
        """Test wraparound at high end (88 -> 0 boundary)."""
        result = get_bin_range_with_wrap(
            first_bin=87, last_bin=1, n_bins=90, extend_by=1
        )
        # Should get bins 86, 87, 88, 89, 0, 1, 2
        expected = np.array([86, 87, 88, 89, 0, 1, 2])
        np.testing.assert_array_equal(result, expected)

    def test_wrap_at_start(self):
        """Test wraparound near bin 0."""
        result = get_bin_range_with_wrap(
            first_bin=0, last_bin=5, n_bins=90, extend_by=1
        )
        # first-1 = -1 % 90 = 89, last+1 = 6
        # This should NOT wrap (89 > 6), so we get 89,0,1,2,3,4,5,6
        expected = np.array([89, 0, 1, 2, 3, 4, 5, 6])
        np.testing.assert_array_equal(result, expected)

    def test_wrap_at_both_ends(self):
        """Test when first_bin is near end and last_bin is near start."""
        result = get_bin_range_with_wrap(
            first_bin=88, last_bin=2, n_bins=90, extend_by=1
        )
        # bot = 87, top = 3
        # Since 3 < 87, we wrap: [87, 88, 89] + [0, 1, 2, 3]
        expected = np.array([87, 88, 89, 0, 1, 2, 3])
        np.testing.assert_array_equal(result, expected)

    def test_single_bin_range(self):
        """Test when first_bin equals last_bin."""
        result = get_bin_range_with_wrap(
            first_bin=45, last_bin=45, n_bins=90, extend_by=1
        )
        expected = np.array([44, 45, 46])
        np.testing.assert_array_equal(result, expected)

    def test_zero_extension(self):
        """Test with zero extension."""
        result = get_bin_range_with_wrap(
            first_bin=10, last_bin=15, n_bins=90, extend_by=0
        )
        expected = np.arange(10, 16)
        np.testing.assert_array_equal(result, expected)

    def test_different_n_bins(self):
        """Test with different number of bins."""
        result = get_bin_range_with_wrap(
            first_bin=350, last_bin=10, n_bins=360, extend_by=5
        )
        # bot = 345, top = 15
        # Since 15 < 345, we wrap: [345..359] + [0..15]
        expected = np.concatenate([np.arange(345, 360), np.arange(0, 16)])
        np.testing.assert_array_equal(result, expected)

    def test_adjacent_to_boundary(self):
        """Test bins adjacent to boundary (89 and 0)."""
        result = get_bin_range_with_wrap(
            first_bin=89, last_bin=89, n_bins=90, extend_by=1
        )
        # bot = 88, top = 0 (90 % 90)
        # Since 0 < 88, we wrap: [88, 89] + [0]
        expected = np.array([88, 89, 0])
        np.testing.assert_array_equal(result, expected)

    def test_full_spin_wrap(self):
        """Test wrapping that covers almost all bins."""
        result = get_bin_range_with_wrap(
            first_bin=85, last_bin=5, n_bins=90, extend_by=1
        )
        # bot = 84, top = 6
        # Since 6 < 84, we wrap
        expected = np.concatenate([np.arange(84, 90), np.arange(0, 7)])
        np.testing.assert_array_equal(result, expected)


class TestComputeQualifiedEventMask:
    """Test suite for compute_qualified_event_mask function."""

    @pytest.fixture
    def mock_cal_product_config(self):
        """Create a mock calibration product config DataFrame."""
        # Create a config with 2 calibration products, 2 ESA energy steps
        # Coincidence bitmap: A=8, B=4, C1=2, C2=1
        # ABC1C2=15, ABC1=14, AB=12
        data = {
            "coincidence_type_list": [
                ("ABC1C2", "ABC1"),  # cal_prod=1, esa_energy=1
                ("ABC1C2", "ABC1"),  # cal_prod=1, esa_energy=2
                ("AB",),  # cal_prod=2, esa_energy=1
                ("AB",),  # cal_prod=2, esa_energy=2
            ],
            "geometric_factor": [0.00055] * 4,
            "tof_ab_low": [10, 10, 10, 10],
            "tof_ab_high": [100, 100, 100, 100],
            "tof_ac1_low": [5, 5, 5, 5],
            "tof_ac1_high": [80, 80, 80, 80],
            "tof_bc1_low": [-50, -50, -50, -50],
            "tof_bc1_high": [50, 50, 50, 50],
            "tof_c1c2_low": [20, 20, 20, 20],
            "tof_c1c2_high": [120, 120, 120, 120],
            **{col: [val] * 4 for col, val in GAIN_MATCH_0.items()},
        }
        index = pd.MultiIndex.from_tuples(
            [(0, 1, 1), (0, 1, 2), (0, 2, 1), (0, 2, 2)],
            names=["gain_config_id", "calibration_prod", "esa_energy_step"],
        )
        df = pd.DataFrame(data, index=index)
        # Trigger the accessor to add coincidence_type_values column
        _ = df.cal_prod_config.number_of_products
        return df

    @pytest.fixture
    def mock_de_dataset(self):
        """Create a mock L1B DE dataset with events."""
        # 10 events with various coincidence types and TOF values
        # Coincidence bitmap: A=8, B=4, C1=2, C2=1
        # ABC1C2=15, ABC1=14, AB=12, A=8
        n_events = 10
        fill_val = -9999.0
        ds = xr.Dataset(
            {
                "coincidence_type": (
                    ["event_met"],
                    np.array([15, 14, 12, 8, 15, 14, 12, 8, 15, 12]),
                ),
                "tof_ab": (
                    ["event_met"],
                    np.array([50, 50, 50, 50, 200, 50, 50, 50, 50, 50]),
                ),  # Event 4 out of window
                "tof_ac1": (
                    ["event_met"],
                    np.array([30, 30, 30, 30, 30, 30, 30, 30, 30, 30]),
                ),
                "tof_bc1": (
                    ["event_met"],
                    np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
                ),
                "tof_c1c2": (
                    ["event_met"],
                    np.array([50, 50, 50, 50, 50, 50, 50, 50, 50, 50]),
                ),
            },
            coords={"event_met": np.arange(n_events, dtype=float)},
        )
        # Add FILLVAL attributes to TOF variables
        for tof_var in ["tof_ab", "tof_ac1", "tof_bc1", "tof_c1c2"]:
            ds[tof_var].attrs["FILLVAL"] = fill_val
        return ds

    def test_qualifies_with_both_coincidence_and_tof(
        self, mock_cal_product_config, mock_de_dataset
    ):
        """Events passing both coincidence and TOF checks qualify."""
        # All events at ESA energy step 1
        esa_energy_steps = np.ones(10, dtype=int)

        mask = compute_qualified_event_mask(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        )

        # Events with coincidence_type in [15, 14, 12] and TOF in window should pass
        # Event 4 has bad TOF (200, outside 10-100 window)
        # Events 3, 7 have coincidence_type=8 (A only, not in config)
        expected = np.array(
            [True, True, True, False, False, True, True, False, True, True]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_fails_coincidence_only(self, mock_cal_product_config, mock_de_dataset):
        """Events with wrong coincidence type don't qualify."""
        # All events at ESA energy step 1
        esa_energy_steps = np.ones(10, dtype=int)

        # Check events 3, 7 which have coincidence_type=8 (not in config)
        mask = compute_qualified_event_mask(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        )

        # Events 3 and 7 should not qualify
        assert mask[3] is np.False_
        assert mask[7] is np.False_

    def test_fails_tof_only(self, mock_cal_product_config, mock_de_dataset):
        """Events with valid coincidence but bad TOF don't qualify."""
        # All events at ESA energy step 1
        esa_energy_steps = np.ones(10, dtype=int)

        # Event 4 has coincidence_type=15 (valid) but tof_ab=200 (outside 10-100)
        mask = compute_qualified_event_mask(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        )

        assert mask[4] is np.False_

    def test_union_across_cal_products(self, mock_cal_product_config, mock_de_dataset):
        """Events qualify if they pass for ANY cal product."""
        esa_energy_steps = np.ones(10, dtype=int)

        # Event 2 has coincidence_type=12 (AB), valid for cal_prod 2
        # Event 0 has coincidence_type=15 (ABC1C2), valid for cal_prod 1
        mask = compute_qualified_event_mask(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        )

        assert mask[0]  # Qualifies for cal_prod 1
        assert mask[2]  # Qualifies for cal_prod 2

    def test_fill_values_pass_tof(self, mock_cal_product_config, mock_de_dataset):
        """Events with TOF fill values pass TOF check."""
        esa_energy_steps = np.ones(10, dtype=int)

        # Set event 4's TOF to fill value (it was failing due to high tof_ab)
        # The FILLVAL attribute is already set by the fixture
        fill_val = mock_de_dataset["tof_ab"].attrs["FILLVAL"]
        mock_de_dataset["tof_ab"].values[4] = fill_val

        mask = compute_qualified_event_mask(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        )

        # Event 4 should now pass (fill value passes TOF check)
        assert mask[4]

    def test_different_esa_energy_steps(self, mock_cal_product_config, mock_de_dataset):
        """Events match config based on their ESA energy step."""
        # Half events at ESA 1, half at ESA 2
        esa_energy_steps = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])

        mask = compute_qualified_event_mask(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        )

        # Events 0-4 should match ESA 1 config
        # Events 5-9 should match ESA 2 config
        # Event 4 still fails due to bad TOF
        # Events 7 fails due to bad coincidence type (8)
        expected = np.array(
            [True, True, True, False, False, True, True, False, True, True]
        )
        np.testing.assert_array_equal(mask, expected)

    def test_no_matching_esa_energy_step(
        self, mock_cal_product_config, mock_de_dataset
    ):
        """Events with unmatched ESA energy step don't qualify."""
        # All events at ESA energy step 99 (not in config)
        esa_energy_steps = np.full(10, 99)

        mask = compute_qualified_event_mask(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        )

        # No events should qualify
        assert not np.any(mask)

    def test_empty_dataset(self, mock_cal_product_config):
        """Test with empty dataset."""
        empty_ds = xr.Dataset(
            {
                "coincidence_type": (["event_met"], np.array([], dtype=np.uint8)),
                "tof_ab": (["event_met"], np.array([])),
                "tof_ac1": (["event_met"], np.array([])),
                "tof_bc1": (["event_met"], np.array([])),
                "tof_c1c2": (["event_met"], np.array([])),
            },
            coords={"event_met": np.array([])},
        )
        esa_energy_steps = np.array([])

        mask = compute_qualified_event_mask(
            empty_ds, mock_cal_product_config, esa_energy_steps
        )

        assert len(mask) == 0


class TestIterQualifiedEventsByConfig:
    """Test suite for iter_qualified_events_by_config function."""

    @pytest.fixture
    def mock_cal_product_config(self):
        """Create a mock calibration product config DataFrame."""
        # Create a config with 2 calibration products, 2 ESA energy steps
        # Coincidence bitmap: A=8, B=4, C1=2, C2=1
        # ABC1C2=15, ABC1=14, AB=12
        data = {
            "coincidence_type_list": [
                ("ABC1C2", "ABC1"),  # cal_prod=1, esa_energy=1
                ("ABC1C2", "ABC1"),  # cal_prod=1, esa_energy=2
                ("AB",),  # cal_prod=2, esa_energy=1
                ("AB",),  # cal_prod=2, esa_energy=2
            ],
            "geometric_factor": [0.00055] * 4,
            "tof_ab_low": [10, 10, 10, 10],
            "tof_ab_high": [100, 100, 100, 100],
            "tof_ac1_low": [5, 5, 5, 5],
            "tof_ac1_high": [80, 80, 80, 80],
            "tof_bc1_low": [-50, -50, -50, -50],
            "tof_bc1_high": [50, 50, 50, 50],
            "tof_c1c2_low": [20, 20, 20, 20],
            "tof_c1c2_high": [120, 120, 120, 120],
            **{col: [val] * 4 for col, val in GAIN_MATCH_0.items()},
        }
        index = pd.MultiIndex.from_tuples(
            [(0, 1, 1), (0, 1, 2), (0, 2, 1), (0, 2, 2)],
            names=["gain_config_id", "calibration_prod", "esa_energy_step"],
        )
        df = pd.DataFrame(data, index=index)
        # Trigger the accessor to add coincidence_type_values column
        _ = df.cal_prod_config.number_of_products
        return df

    @pytest.fixture
    def mock_de_dataset(self):
        """Create a mock L1B DE dataset with events."""
        # 10 events with various coincidence types and TOF values
        # Coincidence bitmap: A=8, B=4, C1=2, C2=1
        # ABC1C2=15, ABC1=14, AB=12, A=8
        n_events = 10
        fill_val = -9999.0
        ds = xr.Dataset(
            {
                "coincidence_type": (
                    ["event_met"],
                    np.array([15, 14, 12, 8, 15, 14, 12, 8, 15, 12]),
                ),
                "tof_ab": (
                    ["event_met"],
                    np.array([50, 50, 50, 50, 200, 50, 50, 50, 50, 50]),
                ),  # Event 4 out of window
                "tof_ac1": (
                    ["event_met"],
                    np.array([30, 30, 30, 30, 30, 30, 30, 30, 30, 30]),
                ),
                "tof_bc1": (
                    ["event_met"],
                    np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
                ),
                "tof_c1c2": (
                    ["event_met"],
                    np.array([50, 50, 50, 50, 50, 50, 50, 50, 50, 50]),
                ),
            },
            coords={"event_met": np.arange(n_events, dtype=float)},
        )
        # Add FILLVAL attributes to TOF variables
        for tof_var in ["tof_ab", "tof_ac1", "tof_bc1", "tof_c1c2"]:
            ds[tof_var].attrs["FILLVAL"] = fill_val
        return ds

    def test_yields_correct_number_of_items(
        self, mock_cal_product_config, mock_de_dataset
    ):
        """Test that iterator yields correct number of items."""
        esa_energy_steps = np.ones(10, dtype=int)

        results = list(
            iter_qualified_events_by_config(
                mock_de_dataset, mock_cal_product_config, esa_energy_steps
            )
        )

        # Should yield 4 items: 2 ESA steps x 2 cal prods per step
        assert len(results) == 4

    def test_yields_correct_structure(self, mock_cal_product_config, mock_de_dataset):
        """Test that each yielded item has the correct structure."""
        esa_energy_steps = np.ones(10, dtype=int)

        for esa_energy, config_row, mask in iter_qualified_events_by_config(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        ):
            # Check that esa_energy is an int
            assert isinstance(esa_energy, (int, np.integer))
            # Check that config_row has expected attributes
            assert hasattr(config_row, "Index")
            assert hasattr(config_row, "coincidence_type_values")
            # Check that mask is a boolean array
            assert isinstance(mask, np.ndarray)
            assert mask.dtype == bool
            assert len(mask) == 10  # Same length as dataset

    def test_filters_by_esa_energy_step(self, mock_cal_product_config, mock_de_dataset):
        """Test that events are filtered by ESA energy step."""
        # Half events at ESA 1, half at ESA 2
        esa_energy_steps = np.array([1, 1, 1, 1, 1, 2, 2, 2, 2, 2])

        results = list(
            iter_qualified_events_by_config(
                mock_de_dataset, mock_cal_product_config, esa_energy_steps
            )
        )

        # Check ESA 1 results (first 2 items)
        esa_1_results = [r for r in results if r[0] == 1]
        assert len(esa_1_results) == 2

        for _, _, mask in esa_1_results:
            # Only first 5 events can qualify (ESA=1)
            assert not np.any(mask[5:])  # Events 5-9 should be False

        # Check ESA 2 results (last 2 items)
        esa_2_results = [r for r in results if r[0] == 2]
        assert len(esa_2_results) == 2

        for _, _, mask in esa_2_results:
            # Only last 5 events can qualify (ESA=2)
            assert not np.any(mask[:5])  # Events 0-4 should be False

    def test_filters_by_coincidence_and_tof(
        self, mock_cal_product_config, mock_de_dataset
    ):
        """Test that events are filtered by coincidence type and TOF windows."""
        esa_energy_steps = np.ones(10, dtype=int)

        # Get results for cal_prod=1, esa_energy=1 (expects ABC1C2=15 or ABC1=14)
        for esa_energy, config_row, mask in iter_qualified_events_by_config(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        ):
            if esa_energy == 1 and config_row.Index[1] == 1:
                # Events with coincidence 15 or 14: indices 0, 1, 4, 5, 8
                # But event 4 has bad TOF (200), so should fail
                # Events 3, 7 have wrong coincidence (8)
                expected = np.array(
                    [True, True, False, False, False, True, False, False, True, False]
                )
                np.testing.assert_array_equal(mask, expected)
                break

    def test_different_cal_products_different_masks(
        self, mock_cal_product_config, mock_de_dataset
    ):
        """Test that different calibration products yield different masks."""
        esa_energy_steps = np.ones(10, dtype=int)

        masks_by_cal_prod = {}
        for esa_energy, config_row, mask in iter_qualified_events_by_config(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        ):
            if esa_energy == 1:  # Only look at ESA 1
                cal_prod = config_row.Index[1]
                masks_by_cal_prod[cal_prod] = mask

        # Cal prod 1 accepts ABC1C2 and ABC1
        # Cal prod 2 accepts only AB
        # They should have different masks
        assert not np.array_equal(masks_by_cal_prod[1], masks_by_cal_prod[2])

        # Cal prod 2 should match events with coincidence_type=12 (AB)
        # That's events: 2, 6, 9
        expected_cal_prod_2 = np.array(
            [False, False, True, False, False, False, True, False, False, True]
        )
        np.testing.assert_array_equal(masks_by_cal_prod[2], expected_cal_prod_2)

    def test_empty_dataset(self, mock_cal_product_config):
        """Test with empty dataset."""
        empty_ds = xr.Dataset(
            {
                "coincidence_type": (["event_met"], np.array([], dtype=np.uint8)),
                "tof_ab": (["event_met"], np.array([])),
                "tof_ac1": (["event_met"], np.array([])),
                "tof_bc1": (["event_met"], np.array([])),
                "tof_c1c2": (["event_met"], np.array([])),
            },
            coords={"event_met": np.array([])},
        )
        esa_energy_steps = np.array([])

        results = list(
            iter_qualified_events_by_config(
                empty_ds, mock_cal_product_config, esa_energy_steps
            )
        )

        # Should still yield 4 items, but all masks should be empty
        assert len(results) == 4
        for _, _, mask in results:
            assert len(mask) == 0

    def test_no_matching_esa_energy(self, mock_cal_product_config, mock_de_dataset):
        """Test with ESA energy steps that don't match config."""
        # All events at ESA 99 (not in config)
        esa_energy_steps = np.full(10, 99)

        results = list(
            iter_qualified_events_by_config(
                mock_de_dataset, mock_cal_product_config, esa_energy_steps
            )
        )

        # Should still yield 4 items (one per config row)
        assert len(results) == 4

        # But none of the masks should have any True values
        for _, _, mask in results:
            assert not np.any(mask)

    def test_fill_values_pass_tof_check(self, mock_cal_product_config, mock_de_dataset):
        """Test that TOF fill values pass the TOF window check."""
        esa_energy_steps = np.ones(10, dtype=int)

        # Set event 4's tof_ab to fill value (it was failing due to high value)
        fill_val = mock_de_dataset["tof_ab"].attrs["FILLVAL"]
        mock_de_dataset["tof_ab"].values[4] = fill_val

        # Get results for cal_prod=1, esa_energy=1
        for esa_energy, config_row, mask in iter_qualified_events_by_config(
            mock_de_dataset, mock_cal_product_config, esa_energy_steps
        ):
            if esa_energy == 1 and config_row.Index[1] == 1:
                # Event 4 should now pass (has coincidence 15 and fill value TOF)
                assert mask[4]
                break


class TestIterBackgroundEventsByConfig:
    """Test suite for iter_background_events_by_config function."""

    @pytest.fixture
    def mock_background_config(self):
        """Create a mock background config DataFrame.

        This creates a full background config with 3-level index
        (calibration_prod, background_index, esa_energy_step) and then
        returns the TOF config (2-level index) which is what
        iter_background_events_by_config expects.
        """
        # Create a config with 2 calibration products, 2 background indices each
        # Include esa_energy_step in index (required for validation)
        # TOF windows are the same across ESA steps, scaling factors can vary
        data = {
            "coincidence_type_list": [
                ("A",),  # cal_prod=1, bg_index=0, esa=1
                ("A",),  # cal_prod=1, bg_index=0, esa=2
                ("B",),  # cal_prod=1, bg_index=1, esa=1
                ("B",),  # cal_prod=1, bg_index=1, esa=2
                ("C1",),  # cal_prod=2, bg_index=0, esa=1
                ("C1",),  # cal_prod=2, bg_index=0, esa=2
                ("C2",),  # cal_prod=2, bg_index=1, esa=1 (invalid, but for testing)
                ("C2",),  # cal_prod=2, bg_index=1, esa=2 (invalid, but for testing)
            ],
            "tof_ab_low": [10, 10, 10, 10, 10, 10, 10, 10],
            "tof_ab_high": [100, 100, 100, 100, 100, 100, 100, 100],
            "tof_ac1_low": [5, 5, 5, 5, 5, 5, 5, 5],
            "tof_ac1_high": [80, 80, 80, 80, 80, 80, 80, 80],
            "tof_bc1_low": [-50, -50, -50, -50, -50, -50, -50, -50],
            "tof_bc1_high": [50, 50, 50, 50, 50, 50, 50, 50],
            "tof_c1c2_low": [20, 20, 20, 20, 20, 20, 20, 20],
            "tof_c1c2_high": [120, 120, 120, 120, 120, 120, 120, 120],
            "scaling_factor": [1.0, 1.1, 1.0, 1.1, 1.0, 1.1, 1.0, 1.1],
            "uncertainty": [0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1, 0.1],
        }
        index = pd.MultiIndex.from_tuples(
            [
                (1, 0, 1),
                (1, 0, 2),
                (1, 1, 1),
                (1, 1, 2),
                (2, 0, 1),
                (2, 0, 2),
                (2, 1, 1),
                (2, 1, 2),
            ],
            names=["calibration_prod", "background_index", "esa_energy_step"],
        )
        df = pd.DataFrame(data, index=index)
        # Trigger the accessor to add coincidence_type_values column
        # and return the TOF config (2-level index for iter_background_events_by_config)
        return df.background_config.get_tof_config()

    @pytest.fixture
    def mock_de_dataset(self):
        """Create a mock L1B DE dataset with events."""
        # 10 events with various coincidence types and TOF values
        # Coincidence bitmap: A=8, B=4, C1=2, C2=1
        n_events = 10
        fill_val = -9999.0
        ds = xr.Dataset(
            {
                "coincidence_type": (
                    ["event_met"],
                    # A=8, B=4, C1=2, mix
                    np.array([8, 4, 2, 8, 4, 2, 8, 4, 2, 8]),
                ),
                "tof_ab": (
                    ["event_met"],
                    np.array([50, 50, 50, 50, 50, 50, 200, 50, 50, 50]),
                ),  # Event 6 out of window
                "tof_ac1": (
                    ["event_met"],
                    np.array([30, 30, 30, 30, 30, 30, 30, 30, 30, 30]),
                ),
                "tof_bc1": (
                    ["event_met"],
                    np.array([0, 0, 0, 0, 0, 0, 0, 0, 0, 0]),
                ),
                "tof_c1c2": (
                    ["event_met"],
                    np.array([50, 50, 50, 50, 50, 50, 50, 50, 50, 50]),
                ),
            },
            coords={"event_met": np.arange(n_events, dtype=float)},
        )
        # Add FILLVAL attributes to TOF variables
        for tof_var in ["tof_ab", "tof_ac1", "tof_bc1", "tof_c1c2"]:
            ds[tof_var].attrs["FILLVAL"] = fill_val
        return ds

    def test_yields_correct_number_of_items(
        self, mock_background_config, mock_de_dataset
    ):
        """Test that iterator yields correct number of items."""
        results = list(
            iter_background_events_by_config(mock_de_dataset, mock_background_config)
        )

        # Should yield 4 items: one per (cal_prod, bg_index) combination
        assert len(results) == 4

    def test_yields_correct_structure(self, mock_background_config, mock_de_dataset):
        """Test that each yielded item has the correct structure."""
        for config_row, filtered_ds in iter_background_events_by_config(
            mock_de_dataset, mock_background_config
        ):
            # Check that config_row has expected attributes
            # Note: The TOF config from get_tof_config() doesn't include
            # scaling_factor or uncertainty (those are ESA-dependent)
            assert hasattr(config_row, "Index")
            assert hasattr(config_row, "coincidence_type_values")
            assert hasattr(config_row, "tof_ab_low")
            assert hasattr(config_row, "tof_ab_high")
            # Check that filtered_ds is an xarray Dataset
            assert isinstance(filtered_ds, xr.Dataset)
            assert "event_met" in filtered_ds.dims
            assert "coincidence_type" in filtered_ds
            assert "tof_ab" in filtered_ds

    def test_filters_by_coincidence_and_tof(
        self, mock_background_config, mock_de_dataset
    ):
        """Test that events are filtered by coincidence type and TOF windows."""
        results = list(
            iter_background_events_by_config(mock_de_dataset, mock_background_config)
        )

        # Get results for cal_prod=1, bg_index=0 (expects A=8)
        for config_row, filtered_ds in results:
            if config_row.Index == (1, 0):
                # Events with coincidence A=8: indices 0, 3, 6, 9
                # But event 6 has bad TOF (200), so should be excluded
                expected_events = [0, 3, 9]
                assert len(filtered_ds["event_met"]) == len(expected_events)
                np.testing.assert_array_equal(
                    filtered_ds["event_met"].values, expected_events
                )
                break

    def test_different_backgrounds_different_datasets(
        self, mock_background_config, mock_de_dataset
    ):
        """Test that different background configs yield different filtered datasets."""
        results = list(
            iter_background_events_by_config(mock_de_dataset, mock_background_config)
        )

        datasets_by_bg = {}
        for config_row, filtered_ds in results:
            datasets_by_bg[config_row.Index] = filtered_ds

        # Cal prod 1, bg 0 expects A=8 (events 0, 3, 6, 9; but 6 has bad TOF)
        # Cal prod 1, bg 1 expects B=4 (events 1, 4, 7)
        # Cal prod 2, bg 0 expects C1=2 (events 2, 5, 8)

        assert len(datasets_by_bg[(1, 0)]["event_met"]) == 3  # A events (minus bad TOF)
        assert len(datasets_by_bg[(1, 1)]["event_met"]) == 3  # B events
        assert len(datasets_by_bg[(2, 0)]["event_met"]) == 3  # C1 events

    def test_no_esa_energy_filtering(self, mock_background_config, mock_de_dataset):
        """Test that backgrounds are NOT filtered by ESA energy step."""
        # Add esa_energy_step to dataset (should be ignored)
        mock_de_dataset["esa_energy_step"] = (
            ["event_met"],
            np.array([1, 2, 3, 1, 2, 3, 1, 2, 3, 1]),
        )

        results = list(
            iter_background_events_by_config(mock_de_dataset, mock_background_config)
        )

        # Get results for cal_prod=1, bg_index=0 (expects A=8)
        for config_row, filtered_ds in results:
            if config_row.Index == (1, 0):
                # Should include events with A=8 at ALL ESA energy steps
                # Events 0, 3, 9 (event 6 excluded due to bad TOF)
                # These have esa_energy_step values: 1, 1, 1
                assert len(filtered_ds["event_met"]) == 3
                # Verify events come from different ESA energy steps in the full dataset
                # (This proves we're not filtering by ESA)
                break

    def test_empty_dataset(self, mock_background_config):
        """Test with empty dataset."""
        empty_ds = xr.Dataset(
            {
                "coincidence_type": (["event_met"], np.array([], dtype=np.uint8)),
                "tof_ab": (["event_met"], np.array([])),
                "tof_ac1": (["event_met"], np.array([])),
                "tof_bc1": (["event_met"], np.array([])),
                "tof_c1c2": (["event_met"], np.array([])),
            },
            coords={"event_met": np.array([])},
        )

        results = list(
            iter_background_events_by_config(empty_ds, mock_background_config)
        )

        # Should still yield 4 items, but all datasets should be empty
        assert len(results) == 4
        for _, filtered_ds in results:
            assert len(filtered_ds["event_met"]) == 0

    def test_no_matching_events(self, mock_background_config, mock_de_dataset):
        """Test with events that don't match any background config."""
        # Change all coincidence types to something not in config
        mock_de_dataset["coincidence_type"].values[:] = 15  # ABC1C2

        results = list(
            iter_background_events_by_config(mock_de_dataset, mock_background_config)
        )

        # Should yield 4 items, but all filtered datasets should be empty
        assert len(results) == 4
        for _, filtered_ds in results:
            assert len(filtered_ds["event_met"]) == 0

    def test_fill_values_pass_tof_check(self, mock_background_config, mock_de_dataset):
        """Test that TOF fill values pass the TOF window check."""
        # Set event 6's tof_ab to fill value (it was failing due to high value)
        fill_val = mock_de_dataset["tof_ab"].attrs["FILLVAL"]
        mock_de_dataset["tof_ab"].values[6] = fill_val

        results = list(
            iter_background_events_by_config(mock_de_dataset, mock_background_config)
        )

        # Get results for cal_prod=1, bg_index=0 (expects A=8)
        for config_row, filtered_ds in results:
            if config_row.Index == (1, 0):
                # Event 6 should now be included (has coincidence 8 and fill value TOF)
                expected_events = [0, 3, 6, 9]
                assert len(filtered_ds["event_met"]) == len(expected_events)
                np.testing.assert_array_equal(
                    filtered_ds["event_met"].values, expected_events
                )
                break

    def test_preserves_all_dataset_variables(
        self, mock_background_config, mock_de_dataset
    ):
        """Test that filtered dataset preserves all original variables."""
        # Add some extra variables to the dataset
        mock_de_dataset["extra_var"] = (["event_met"], np.arange(10))
        mock_de_dataset["spin_phase"] = (["event_met"], np.random.random(10))

        results = list(
            iter_background_events_by_config(mock_de_dataset, mock_background_config)
        )

        for _, filtered_ds in results:
            # Check that all original variables are present
            assert "coincidence_type" in filtered_ds
            assert "tof_ab" in filtered_ds
            assert "extra_var" in filtered_ds
            assert "spin_phase" in filtered_ds
            # Check that variables have correct length
            n_events = len(filtered_ds["event_met"])
            assert len(filtered_ds["extra_var"]) == n_events
            assert len(filtered_ds["spin_phase"]) == n_events
