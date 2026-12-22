"""Test coverage for imap_processing.hi.l2.hi_l2.py"""

from unittest import mock
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from imap_processing.cdf.utils import load_cdf, write_cdf
from imap_processing.ena_maps.ena_maps import (
    HealpixSkyMap,
    HiPointingSet,
    RectangularSkyMap,
)
from imap_processing.ena_maps.utils.naming import MapDescriptor
from imap_processing.hi.hi_l2 import (
    CALIBRATION_UNCERTAINTY_FRACTION,
    _calculate_improved_stat_variance,
    add_gain_config_dim,
    calculate_all_rates_and_intensities,
    calculate_ena_intensity,
    calculate_ena_signal_rates,
    cleanup_intermediate_variables,
    combine_calibration_products,
    combine_maps,
    create_sky_map_from_psets,
    esa_energy_df,
    get_pset_gain_config_id,
    hi_l2,
    process_single_pset,
    validate_pset_products,
)
from imap_processing.hi.utils import CalibrationProductConfig
from imap_processing.spice.geometry import SpiceFrame

# Map variables that have a gain_config_id dim in a real L2 map
GAIN_CONFIG_VARS = (
    "ena_count",
    "exposure_factor",
    "geometric_factor",
    "ena_signal_rates",
    "ena_signal_rate_stat_unc",
    "ena_intensity",
    "ena_intensity_stat_uncert",
    "bg_intensity_sys_err",
)


def with_gain_config_dim(ds, gain_config_id=0):
    """Give the per-product map variables a length-1 gain_config_id dim."""
    ds = ds.copy()
    for var in GAIN_CONFIG_VARS:
        if var in ds:
            ds[var] = (
                ds[var]
                .expand_dims(gain_config_id=[gain_config_id])
                .transpose("epoch", "gain_config_id", ..., missing_dims="ignore")
            )
    return ds


@pytest.fixture(scope="module")
def empty_rectangular_map_dataset() -> xr.Dataset:
    """Generate an empty rectangular map Dataset with coords only"""
    coords = {
        "epoch": 1,
        "esa_energy_step": 9,
        "calibration_prod": 2,
        "spatial": 12,
    }
    map_ds = xr.Dataset(
        coords={
            k: xr.DataArray(
                np.arange(v) + 1 if k == "esa_energy_step" else np.arange(v),
                name=k,
                dims=[k],
            )
            for k, v in coords.items()
        },
    )
    return map_ds


@pytest.fixture
def l1c_pset_path(hi_l1_test_data_path):
    """Path to the L1C PSET test file, which is external test data."""
    return hi_l1_test_data_path / "imap_hi_l1c_45sensor-pset_20250415_v998.cdf"


@pytest.fixture
def esa_energies_lut_path(hi_l1_test_data_path):
    return hi_l1_test_data_path / "imap_hi_90sensor-esa-energies_20240101_v001.csv"


@pytest.fixture
def geometric_factors_path(hi_l1_test_data_path):
    return hi_l1_test_data_path / "imap_hi_90sensor-cal-prod_20240101_v001.csv"


@pytest.fixture
def esa_eta_fit_factors_path(imap_tests_path):
    return (
        imap_tests_path
        / "ena_maps/data/imap_hi_90sensor-esa-eta-fit-factors_20240101_v001.csv"
    )


@pytest.fixture
def anc_path_dict(
    esa_energies_lut_path, geometric_factors_path, esa_eta_fit_factors_path
):
    path_dict = {
        "cal-prod": geometric_factors_path,
        "esa-energies": esa_energies_lut_path,
        "esa-eta-fit-factors": esa_eta_fit_factors_path,
    }
    return path_dict


@pytest.fixture
def sample_map_dataset():
    """Generate a realistic map dataset for testing calibration product combining"""
    coords = {
        "epoch": 1,
        "esa_energy_step": 3,
        "calibration_prod": 3,
        "longitude": 4,
        "latitude": 2,
    }

    coords = {
        k: xr.DataArray(
            np.arange(v) + 1 if k == "esa_energy_step" else np.arange(v),
            name=k,
            dims=[k],
        )
        for k, v in coords.items()
    }

    # Create fake geometric factors (different sensitivities)
    geometric_factors = xr.DataArray(
        np.array([[1.0, 2.0, 0.5], [1.5, 3.0, 0.75], [2.0, 4.0, 1.0]]),
        dims=["esa_energy_step", "calibration_prod"],
    )

    # ESA energies
    esa_energies = xr.DataArray(
        np.array([0.5, 0.75, 1.1]),
        dims=["esa_energy_step"],
    )

    # Create sample data with some realistic structure
    shape = tuple(darray.size for darray in coords.values())

    np.random.seed(42)  # For reproducible tests

    # Create test dataset
    test_ds = xr.Dataset(
        {
            "ena_signal_rates": xr.DataArray(
                np.random.rand(*shape) * 1000 + 100, dims=list(coords.keys())
            ),
            "ena_intensity": xr.DataArray(
                np.random.rand(*shape) * 100 + 50, dims=list(coords.keys())
            ),
            "ena_intensity_stat_uncert": xr.DataArray(
                np.random.rand(*shape) * 10 + 5, dims=list(coords.keys())
            ),
            "bg_intensity_sys_err": xr.DataArray(
                np.random.rand(*shape) * 5 + 1, dims=list(coords.keys())
            ),
            "bg_rate": xr.DataArray(
                np.random.rand(*shape) * 20 + 5, dims=list(coords.keys())
            ),
            "bg_rate_sys_err": xr.DataArray(
                np.random.rand(*shape) * 2 + 1, dims=list(coords.keys())
            ),
            "exposure_factor": xr.DataArray(
                np.random.rand(*shape) * 5 + 1, dims=list(coords.keys())
            ),
            "ena_count": xr.DataArray(
                np.random.randint(0, 100, size=shape), dims=list(coords.keys())
            ),
        },
        coords=coords,
    )

    return with_gain_config_dim(test_ds), geometric_factors, esa_energies


@pytest.mark.parametrize(
    "descriptor_str",
    [
        "h90-ena-h-sf-nsp-full-hae-4deg-3mo",
        "h90-ena-h-hf-nsp-ram-gcs-6deg-3mo",
    ],
)
@pytest.mark.external_test_data
@pytest.mark.external_kernel
def test_hi_l2(
    descriptor_str,
    l1c_pset_path,
    anc_path_dict,
    imap_ena_sim_metakernel,
):
    """Integration type test for hi_l2()"""
    l2_dataset = hi_l2(
        [l1c_pset_path],
        anc_path_dict,
        descriptor_str,
    )[0]
    assert isinstance(l2_dataset, xr.Dataset)

    # Check some global attributes
    assert l2_dataset.attrs["Data_type"].startswith(f"L2_{descriptor_str}")
    assert l2_dataset.attrs["Logical_source"] == f"imap_hi_l2_{descriptor_str}"
    assert l2_dataset.attrs["Logical_source_description"].startswith(
        "IMAP-Hi Instrument Level-2"
    )

    assert len(l2_dataset.data_vars) == 21
    np.testing.assert_array_equal(
        l2_dataset["ena_intensity"].dims, ["epoch", "energy", "longitude", "latitude"]
    )
    # ena_count, bg_rate, bg_rate_sys_err, and the two split-out systematic
    # error components must survive to the final CDF output (previously
    # "counts" was silently dropped for lacking a CDF attribute definition,
    # and bg_rate/bg_rate_sys_err were dropped as "intermediate" variables).
    for var_name in [
        "ena_count",
        "bg_rate",
        "bg_rate_sys_err",
        "bg_intensity_sys_err",
        "ena_intensity_calibration_sys_err",
    ]:
        assert var_name in l2_dataset.data_vars
    assert "counts" not in l2_dataset.data_vars
    # Test ISTP compliance by writing the CDF
    write_cdf(l2_dataset, istp=True)


@patch(
    "imap_processing.ena_maps.ena_maps.RectangularSkyMap.build_cdf_dataset",
    autospec=True,
)
@patch("imap_processing.hi.hi_l2.calculate_all_rates_and_intensities")
@patch("imap_processing.hi.hi_l2.create_sky_map_from_psets")
def test_hi_l2_uses_descriptor_to_setup_map(
    mock_create_sky_map_from_psets,
    mock_calculate_all_rates_and_intensities,
    mock_map_build_cdf_dataset,
):
    """Test that hi_l2 uses the descriptor to set up the map correctly."""
    pset_path = "fake_pset.cdf"  # Not used due to mocking
    descriptor_str = "h90-ena-h-sf-nsp-full-hnu-2deg-3mo"
    rect_map = MapDescriptor.from_string(descriptor_str).to_empty_map()

    # create_sky_map_from_psets returns a dict with spin_phase key
    mock_create_sky_map_from_psets.return_value = {"full": rect_map}
    # calculate_all_rates_and_intensities modifies and returns the map data
    mock_calculate_all_rates_and_intensities.side_effect = lambda ds, *args: ds
    mock_map_build_cdf_dataset.return_value = xr.Dataset()

    _ = hi_l2([pset_path], None, descriptor_str)[0]

    assert rect_map.spice_reference_frame == SpiceFrame.IMAP_HNU
    assert rect_map.spacing_deg == 2.0

    mock_map_build_cdf_dataset.assert_called_with(
        rect_map, "hi", "l2", descriptor_str, sensor="90"
    )


@pytest.mark.parametrize(
    "descriptor_str, expected_keys",
    [
        ("h90-ena-h-sf-nsp-full-gcs-6deg-3mo", ["full"]),
        ("h90-ena-h-sf-nsp-ram-gcs-6deg-3mo", ["ram"]),
        ("h90-ena-h-hf-nsp-ram-gcs-6deg-3mo", ["ram"]),
        ("h90-ena-h-hf-nsp-full-gcs-6deg-3mo", ["ram", "anti"]),
    ],
)
@pytest.mark.external_test_data
def test_create_sky_map_from_psets(
    l1c_pset_path,
    anc_path_dict,
    furnish_kernels,
    descriptor_str,
    expected_keys,
):
    """Test coverage for create_sky_map_from_psets()"""
    kernels = [
        "imap_sclk_0000.tsc",
        "imap_science_130.tf",
        "naif0012.tls",
        "imap_spk_demo.bsp",
        "de440s.bsp",
    ]
    with furnish_kernels(kernels):
        map_descriptor = MapDescriptor.from_string(descriptor_str)
        sky_maps = create_sky_map_from_psets(
            [l1c_pset_path],
            anc_path_dict,
            map_descriptor,
        )

    # Check that returned dict has expected keys
    assert isinstance(sky_maps, dict)
    assert set(sky_maps.keys()) == set(expected_keys)

    # Check each map in the dict
    for sky_map in sky_maps.values():
        assert isinstance(sky_map, RectangularSkyMap)
        assert sky_map.spacing_deg == 6
        assert sky_map.spice_reference_frame == SpiceFrame.IMAP_GCS

        # Check that ESA energy data was added to the map
        assert "energy_delta_minus" in sky_map.data_1d
        assert "energy_delta_plus" in sky_map.data_1d
        assert "energy" in sky_map.data_1d.coords

        # Test that we got some non-zero values
        for var_name in ["ena_count", "exposure_factor", "obs_date"]:
            assert var_name in sky_map.data_1d.data_vars
            assert np.nanmax(sky_map.data_1d[var_name].data) > 0

        # If the CG correction ran, check that the energy_sc variable is present
        if "-hf-" in descriptor_str:
            assert "energy_sc" in sky_map.data_1d.data_vars
            assert np.nanmax(sky_map.data_1d["energy_sc"].data) > 0

    # With a single PSET input, the valid obs_date values should be very close
    # to the PSET midpoint. Convert to seconds to set reasonable comparison
    # tolerance.
    first_map = next(iter(sky_maps.values()))
    pset = load_cdf(l1c_pset_path)
    pset_midpoint = (pset["epoch"].values[0] + pset["epoch_delta"].values[0] / 2) / 1e9
    np.testing.assert_allclose(
        np.nanmax(first_map.data_1d["obs_date"].data) / 1e9,
        pset_midpoint,
        atol=60,
    )


def test_create_sky_map_from_psets_healpix_not_supported():
    """Test that NotImplementedError is raised when HealpixSkyMap is returned."""
    # Create a mock descriptor that returns a HealpixSkyMap
    mock_descriptor = mock.Mock()
    mock_descriptor.frame_descriptor = "sf"
    mock_descriptor.spin_phase = "full"

    # Create a mock HealpixSkyMap
    mock_healpix_map = mock.Mock(spec=HealpixSkyMap)
    mock_descriptor.to_empty_map.return_value = mock_healpix_map

    with pytest.raises(NotImplementedError, match="Healpix map output not supported"):
        create_sky_map_from_psets(
            ["fake_pset.cdf"],  # non-empty psets list
            {},  # empty ancillary dict
            mock_descriptor,
        )


def test_calculate_ena_signal_rates(empty_rectangular_map_dataset):
    """Test coverage for calculate_ena_signal_rates"""
    # Start with an empty (coords only) dataset
    map_ds = empty_rectangular_map_dataset.copy()
    # Add some data_vars needed for the signal rates calculations
    counts_shape = tuple(map_ds.sizes.values())
    exposure_sizes = {k: v for k, v in map_ds.sizes.items() if k != "calibration_prod"}
    # By using np.arange % n_i where no n shares a common factor with any other n,
    # we ensure that each unique combination is encountered in a PSET bin.
    map_ds.update(
        {
            "ena_count": xr.DataArray(
                np.arange(np.prod(tuple(map_ds.sizes.values()))).reshape(counts_shape)
                % 5,
                name="ena_count",
                dims=list(map_ds.sizes.keys()),
            ),
            "exposure_factor": xr.DataArray(
                np.arange(np.prod(tuple(exposure_sizes.values()))).reshape(
                    tuple(exposure_sizes.values())
                )
                % 3,
                name="exposure_factor",
                dims=list(exposure_sizes.keys()),
            ),
            "bg_rate": xr.DataArray(
                np.arange(np.prod(tuple(map_ds.sizes.values()))).reshape(counts_shape)
                % 2,
                name="bg_rate",
                dims=list(map_ds.sizes.keys()),
            ),
        }
    )
    result_ds = calculate_ena_signal_rates(map_ds)
    # Function now returns the modified dataset
    assert isinstance(result_ds, xr.Dataset)
    for var_name in ["ena_signal_rates", "ena_signal_rate_stat_unc"]:
        assert var_name in result_ds
        assert result_ds[var_name].shape == counts_shape
    # Verify that there are no negative signal rates. The synthetic data combination
    # where ena_count = 0, exposure_factor = 1, and bg_rate = 1 would result in
    # an ena_signal_rate of (0 / 1) - 1 = -1
    assert np.nanmin(result_ds["ena_signal_rates"].values) >= 0
    # Verify that the minimum finite uncertainty is sqrt(1) / exposure_factor.
    # The max exposure factor is 2, so we can expect the minimum finite
    # uncertainty value to be 1/2.
    assert np.nanmin(result_ds["ena_signal_rate_stat_unc"].values) == 1 / 2


@pytest.fixture
def ena_intensity_map_ds(empty_rectangular_map_dataset):
    """Fixture that produces a dataset to use in testing ena_intensity."""
    # Start with an empty (coords only) dataset
    map_ds = empty_rectangular_map_dataset.copy()
    # Add some data_vars needed for the ena intensity calculations
    var_shape = tuple(map_ds.sizes.values())
    map_ds.update(
        {
            "ena_signal_rates": xr.DataArray(
                np.arange(np.prod(tuple(map_ds.sizes.values()))).reshape(var_shape) % 5,
                name="ena_signal_rates",
                dims=list(map_ds.sizes.keys()),
            ),
            "ena_signal_rate_stat_unc": xr.DataArray(
                np.arange(np.prod(tuple(map_ds.sizes.values()))).reshape(var_shape) % 4
                + 1,
                name="ena_signal_rate_stat_unc",
                dims=list(map_ds.sizes.keys()),
            ),
            "bg_rate_sys_err": xr.DataArray(
                np.arange(np.prod(tuple(map_ds.sizes.values()))).reshape(var_shape) % 3
                + 1,
                name="bg_rate_sys_err",
                dims=list(map_ds.sizes.keys()),
            ),
            "ena_count": xr.DataArray(
                np.arange(np.prod(tuple(map_ds.sizes.values()))).reshape(var_shape),
                name="ena_count",
                dims=list(map_ds.sizes.keys()),
            ),
        }
    )

    map_ds["geometric_factor"] = xr.full_like(
        map_ds["bg_rate_sys_err"], 1e-3, dtype=float
    )

    # Add required background data
    bg_shape = tuple(
        map_ds.sizes[k] for k in map_ds.sizes.keys() if k != "calibration_prod"
    )
    map_ds.update(
        {
            "bg_rate": xr.DataArray(
                np.ones(bg_shape) * 5.0,
                dims=[d for d in map_ds.sizes.keys() if d != "calibration_prod"],
            ),
            "exposure_factor": xr.DataArray(
                np.ones(bg_shape) * 2.0,
                dims=[d for d in map_ds.sizes.keys() if d != "calibration_prod"],
            ),
        }
    )
    return with_gain_config_dim(map_ds)


def test_calculate_ena_intensity(ena_intensity_map_ds, anc_path_dict):
    """Test coverage for calculate_ena_intensity"""
    descriptor_str = "h90-ena-h-sf-nsp-full-gcs-6deg-3mo"
    map_descriptor = MapDescriptor.from_string(descriptor_str)

    result_ds = calculate_ena_intensity(
        ena_intensity_map_ds, anc_path_dict, map_descriptor
    )

    for var_name in [
        "ena_intensity",
        "ena_intensity_stat_uncert",
        "bg_intensity_sys_err",
    ]:
        assert var_name in result_ds
        # Check that calibration_prod dimension has been removed
        assert "calibration_prod" not in result_ds[var_name].dims


@pytest.mark.parametrize(
    "descriptor_str, flux_corrected",
    [
        ("h90-ena-h-sf-nsp-anti-gcs-6deg-3mo", True),
        ("h90-enaraw-h-hf-nsp-ram-gcs-6deg-3mo", False),
    ],
)
@mock.patch("imap_processing.hi.hi_l2.PowerLawFluxCorrector", autospec=True)
def test_calculate_ena_intensity_flux_correction_logic(
    mock_flux_corrector_class,
    descriptor_str,
    flux_corrected,
    ena_intensity_map_ds,
    anc_path_dict,
):
    """Test that flux correction is applied based on map descriptor."""
    # Create a mock instance that will be returned when PowerLawFluxCorrector
    # is instantiated
    mock_instance = mock_flux_corrector_class.return_value
    mock_instance.apply_flux_correction.side_effect = (
        lambda intensity, stat_unc, energy: (intensity, stat_unc)
    )

    map_descriptor = MapDescriptor.from_string(descriptor_str)
    _ = calculate_ena_intensity(ena_intensity_map_ds, anc_path_dict, map_descriptor)

    # Now check if the method was called based on the flux_corrected expectation
    if flux_corrected:
        mock_instance.apply_flux_correction.assert_called_once()
    else:
        mock_instance.apply_flux_correction.assert_not_called()


@mock.patch("imap_processing.hi.hi_l2.PowerLawFluxCorrector", autospec=True)
def test_calculate_ena_intensity_scales_background_systematic_by_flux_ratio(
    mock_flux_corrector_class, ena_intensity_map_ds, anc_path_dict
):
    """Test that bg_intensity_sys_err is flux-corrected.

    The background-derived systematic error is computed before the flux
    correction is applied to ena_intensity, so it must be rescaled by the same
    ratio the correction applies to ena_intensity, or it will become
    inconsistent with the corrected intensity.
    """
    # Correction doubles the intensity (and leaves stat_unc unchanged) so the
    # resulting flux correction ratio is exactly 2.0 everywhere.
    mock_instance = mock_flux_corrector_class.return_value
    mock_instance.apply_flux_correction.side_effect = (
        lambda intensity, stat_unc, energy: (intensity * 2.0, stat_unc)
    )

    # "raw" descriptor skips flux correction entirely, giving the uncorrected
    # baseline value of bg_intensity_sys_err to compare against.
    raw_descriptor = MapDescriptor.from_string("h90-enaraw-h-sf-nsp-full-gcs-6deg-3mo")
    uncorrected_ds = ena_intensity_map_ds.copy(deep=True)
    uncorrected_result = calculate_ena_intensity(
        uncorrected_ds, anc_path_dict, raw_descriptor
    )
    expected_uncorrected_bg_sys_err = uncorrected_result[
        "bg_intensity_sys_err"
    ].values.copy()

    map_descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")
    corrected_ds = ena_intensity_map_ds.copy(deep=True)
    corrected_result = calculate_ena_intensity(
        corrected_ds, anc_path_dict, map_descriptor
    )

    np.testing.assert_allclose(
        corrected_result["bg_intensity_sys_err"].values,
        expected_uncorrected_bg_sys_err * 2.0,
    )


def test_combine_calibration_products(sample_map_dataset):
    """Test coverage for combine_calibration_products"""
    test_ds, geometric_factors, esa_energies = sample_map_dataset

    # Make a copy to avoid modifying the fixture
    test_ds_copy = test_ds.copy(deep=True)

    result_ds = combine_calibration_products(
        test_ds_copy, geometric_factors, esa_energies
    )

    # Check that all expected variables are present
    expected_vars = [
        "ena_intensity",
        "ena_intensity_stat_uncert",
        "bg_intensity_sys_err",
    ]
    for var_name in expected_vars:
        assert var_name in result_ds
        # Check that the product dimensions have been removed
        assert "calibration_prod" not in result_ds[var_name].dims
        assert "gain_config_id" not in result_ds[var_name].dims
        # Check that other dimensions are preserved
        expected_dims = [
            d
            for d in test_ds["ena_intensity"].dims
            if d not in ("calibration_prod", "gain_config_id")
        ]
        assert list(result_ds[var_name].dims) == expected_dims

    # Check that combined flux is finite where input data is valid
    combined_flux = result_ds["ena_intensity"]
    assert np.any(np.isfinite(combined_flux.values)), (
        "No valid combined flux values produced"
    )

    # Check that combined uncertainty is reasonable
    combined_unc = result_ds["ena_intensity_stat_uncert"]
    assert np.all(combined_unc.values[np.isfinite(combined_unc.values)] >= 0), (
        "Combined uncertainty should be non-negative"
    )

    # Check systematic error combination (root sum of squares)
    input_sys_err = test_ds["bg_intensity_sys_err"]
    expected_sys_err = np.sqrt(
        (input_sys_err**2).sum(dim=["gain_config_id", "calibration_prod"])
    )
    combined_sys_err = result_ds["bg_intensity_sys_err"]

    np.testing.assert_array_almost_equal(
        combined_sys_err.values, expected_sys_err.values, decimal=10
    )


def test_calculate_improved_variance(sample_map_dataset):
    """Test _calculate_improved_stat_variance function"""
    test_ds, geometric_factors, esa_energies = sample_map_dataset

    improved_unc = _calculate_improved_stat_variance(
        test_ds, geometric_factors, esa_energies
    )

    # Check that result has same shape as input statistical uncertainties
    original_unc = test_ds["ena_intensity_stat_uncert"]
    assert improved_unc.sizes == original_unc.sizes

    # Check that improved uncertainties are finite and non-negative
    assert np.all(improved_unc.values >= 0)
    assert np.all(np.isfinite(improved_unc.values))


def test_calculate_improved_variance_single_product():
    """Test improved variance with single calibration product"""
    coords = {
        "epoch": 1,
        "esa_energy_step": 1,
        "calibration_prod": 1,
        "longitude": 1,
        "latitude": 1,
    }

    geom_factors = xr.DataArray(
        np.array([[1.0]]), dims=["esa_energy_step", "calibration_prod"]
    )

    esa_energies = xr.DataArray(np.array([1.0]), dims=["esa_energy_step"])

    test_ds = xr.Dataset(
        {
            "ena_intensity": xr.DataArray(
                np.array([[[[[100.0]]]]]), dims=list(coords.keys())
            ),
            "ena_intensity_stat_uncert": xr.DataArray(
                np.array([[[[[10.0]]]]]), dims=list(coords.keys())
            ),
        }
    )

    test_ds = with_gain_config_dim(test_ds)
    improved_var = _calculate_improved_stat_variance(
        test_ds, geom_factors, esa_energies
    )

    # With single product, should return original uncertainties
    np.testing.assert_array_equal(
        improved_var.values, test_ds["ena_intensity_stat_uncert"].values ** 2
    )


def test_esa_energy_lookup(esa_energies_lut_path):
    """Test coverage for esa_energy_df()"""
    esa_energy_steps = np.array([1, 2, 3, 3, 7, 8, 9])
    expected_energies = np.array([0.5, 0.75, 1.1, 1.1, 5.7, 8.52, 12.8])
    energy_df = esa_energy_df(esa_energies_lut_path, esa_energy_steps)
    retrieved_energies = energy_df["nominal_central_energy"].values
    np.testing.assert_array_equal(retrieved_energies, expected_energies)
    assert "bandpass_fwhm" in energy_df


def test_weighted_average_mathematical_correctness():
    """Test mathematical properties of the weighted average"""
    # Create a simple test case where we can verify the weighted average manually
    coords = {
        "epoch": 1,
        "esa_energy_step": 1,
        "calibration_prod": 2,
        "longitude": 1,
        "latitude": 1,
    }

    # Simple test data
    flux_values = np.array([100.0, 200.0]).reshape(1, 1, 2, 1, 1)
    stat_unc_values = np.array([10.0, 20.0]).reshape(1, 1, 2, 1, 1)
    sys_err_values = np.array([5.0, 10.0]).reshape(1, 1, 2, 1, 1)

    test_ds = xr.Dataset(
        {
            "ena_intensity": xr.DataArray(flux_values, dims=list(coords.keys())),
            "ena_intensity_stat_uncert": xr.DataArray(
                stat_unc_values, dims=list(coords.keys())
            ),
            "bg_intensity_sys_err": xr.DataArray(
                sys_err_values, dims=list(coords.keys())
            ),
            "ena_signal_rates": xr.DataArray(
                np.array([100.0, 400.0]).reshape(1, 1, 2, 1, 1),
                dims=list(coords.keys()),
            ),
            "bg_rate": xr.DataArray(
                np.array([5.0]).reshape(1, 1, 1, 1),
                dims=[d for d in coords.keys() if d != "calibration_prod"],
            ),
            "exposure_factor": xr.DataArray(
                np.array([2.0]).reshape(1, 1, 1, 1),
                dims=[d for d in coords.keys() if d != "calibration_prod"],
            ),
            "bg_rate_sys_err": xr.DataArray(
                np.array([1.0, 2.0]).reshape(1, 1, 2, 1, 1), dims=list(coords.keys())
            ),
            "ena_count": xr.DataArray(
                np.array([50.0, 100.0]).reshape(1, 1, 2, 1, 1), dims=list(coords.keys())
            ),
        }
    )

    geom_factors = xr.DataArray(
        np.array([[1.0, 2.0]]), dims=["esa_energy_step", "calibration_prod"]
    )

    esa_energies = xr.DataArray(np.array([1.0]), dims=["esa_energy_step"])

    result_ds = combine_calibration_products(
        with_gain_config_dim(test_ds), geom_factors, esa_energies
    )

    # Check that results are finite and reasonable
    assert np.isfinite(result_ds["ena_intensity"].values[0, 0, 0, 0])
    assert result_ds["ena_intensity_stat_uncert"].values[0, 0, 0, 0] > 0
    assert result_ds["bg_intensity_sys_err"].values[0, 0, 0, 0] > 0

    # Systematic error should be root sum of squares
    expected_sys_err = np.sqrt(5.0**2 + 10.0**2)
    np.testing.assert_almost_equal(
        result_ds["bg_intensity_sys_err"].values[0, 0, 0, 0],
        expected_sys_err,
        decimal=10,
    )


def test_statistical_uncertainty_combination_correctness():
    """Test that statistical uncertainties are combined correctly."""
    coords = {
        "epoch": 1,
        "esa_energy_step": 1,
        "calibration_prod": 2,
        "longitude": 1,
        "latitude": 1,
    }

    # Create simple case with known statistical uncertainties
    stat_unc_values = np.array([5.0, 10.0]).reshape(1, 1, 2, 1, 1)
    sys_err_values = np.array([2.0, 4.0]).reshape(1, 1, 2, 1, 1)
    flux_values = np.array([90.0, 210.0]).reshape(1, 1, 2, 1, 1)

    test_ds = xr.Dataset(
        {
            "ena_intensity": xr.DataArray(flux_values, dims=list(coords.keys())),
            "ena_intensity_stat_uncert": xr.DataArray(
                stat_unc_values, dims=list(coords.keys())
            ),
            "bg_intensity_sys_err": xr.DataArray(
                sys_err_values, dims=list(coords.keys())
            ),
            "ena_signal_rates": xr.DataArray(flux_values, dims=list(coords.keys())),
            "bg_rate": xr.DataArray(
                np.array([1.0, 2.0]).reshape(1, 1, 2, 1, 1), dims=list(coords.keys())
            ),
            "exposure_factor": xr.DataArray(
                np.array([1.0, 1.0]).reshape(1, 1, 2, 1, 1), dims=list(coords.keys())
            ),
            "bg_rate_sys_err": xr.DataArray(
                np.array([0.5, 1.0]).reshape(1, 1, 2, 1, 1), dims=list(coords.keys())
            ),
            "ena_count": xr.DataArray(
                np.array([90.0, 210.0]).reshape(1, 1, 2, 1, 1), dims=list(coords.keys())
            ),
        }
    )

    geom_factors = xr.DataArray(
        np.array([[1.0, 2.0]]),
        dims=["esa_energy_step", "calibration_prod"],
    )

    esa_energies = xr.DataArray(np.array([1.0]), dims=["esa_energy_step"])

    result_ds = combine_calibration_products(
        with_gain_config_dim(test_ds), geom_factors, esa_energies
    )

    # Manual calculation of expected statistical uncertainty combination
    # combined_stat_unc = sqrt(1/sum(1 / stat_unc**2))
    expected_combined_stat_unc = np.sqrt(1 / np.sum(1 / stat_unc_values**2))
    # Improved variance (Algorithm Doc 3.1.2): pooled signal rate per unit
    # geometric factor = (90 + 210) / (1 + 2) = 100, so the estimated signal
    # rates are [100, 200]. Variance = (bg + rate) / (t * (gf * E)**2)
    # = [101 / 1, 202 / 4].
    flux_weights = 1.0 / np.array([101, 50.5])
    expected_flux = np.sum(flux_values.squeeze() * flux_weights) / np.sum(flux_weights)

    np.testing.assert_almost_equal(
        result_ds["ena_intensity_stat_uncert"].values,
        expected_combined_stat_unc,
        decimal=10,
    )

    np.testing.assert_almost_equal(
        result_ds["ena_intensity"].values, expected_flux, decimal=10
    )


def test_combine_calibration_products_edge_cases():
    """Test edge cases for combine_calibration_products"""
    # Test with single calibration product
    coords = {
        "epoch": 1,
        "esa_energy_step": 1,
        "calibration_prod": 1,
        "longitude": 1,
        "latitude": 1,
    }

    test_ds = xr.Dataset(
        {
            "ena_intensity": xr.DataArray(
                np.array([100.0]).reshape(1, 1, 1, 1, 1), dims=list(coords.keys())
            ),
            "ena_intensity_stat_uncert": xr.DataArray(
                np.array([10.0]).reshape(1, 1, 1, 1, 1), dims=list(coords.keys())
            ),
            "bg_intensity_sys_err": xr.DataArray(
                np.array([5.0]).reshape(1, 1, 1, 1, 1), dims=list(coords.keys())
            ),
            "bg_rate": xr.DataArray(
                np.array([1.0]).reshape(1, 1, 1, 1, 1), dims=list(coords.keys())
            ),
            "bg_rate_sys_err": xr.DataArray(
                np.array([0.5]).reshape(1, 1, 1, 1, 1), dims=list(coords.keys())
            ),
            "ena_count": xr.DataArray(
                np.array([100.0]).reshape(1, 1, 1, 1, 1), dims=list(coords.keys())
            ),
            "exposure_factor": xr.DataArray(
                np.array([1.0]).reshape(1, 1, 1, 1, 1), dims=list(coords.keys())
            ),
        }
    )

    geom_factors = xr.DataArray(
        np.array([[1.0]]), dims=["esa_energy_step", "calibration_prod"]
    )

    esa_energies = xr.DataArray(np.array([1.0]), dims=["esa_energy_step"])

    result_ds = combine_calibration_products(
        with_gain_config_dim(test_ds), geom_factors, esa_energies
    )

    # With single calibration product, should return dataset unchanged
    # (but without calib_prod dim). The intensity value should be the same.
    np.testing.assert_almost_equal(result_ds["ena_intensity"].values[0, 0, 0, 0], 100.0)

    # Check that calibration_prod dimension was removed
    for var in [
        "ena_intensity",
        "ena_intensity_stat_uncert",
        "bg_intensity_sys_err",
        "bg_rate",
        "bg_rate_sys_err",
        "ena_count",
    ]:
        assert "calibration_prod" not in result_ds[var].dims


def test_combine_calibration_products_nan_handling():
    """Test that combine_calibration_products handles NaN values correctly.

    Tests the skipna=True, min_count=1 behavior:
    - When one calibration product has NaN, the result should use the valid values
    - When ALL calibration products have NaN at a position, the result should be NaN
    """
    # Create test dataset with 2 calibration products
    coords = {
        "epoch": 1,
        "esa_energy_step": 2,
        "calibration_prod": 2,
        "longitude": 2,
        "latitude": 1,
    }

    # Shape: (1, 2, 2, 2, 1) - epoch, energy, cal_prod, lon, lat
    shape = (1, 2, 2, 2, 1)

    # Create base arrays with valid values
    intensity = np.full(shape, 100.0)
    stat_uncert = np.full(shape, 10.0)
    sys_err = np.full(shape, 5.0)
    signal_rates = np.full(shape, 500.0)
    bg_rate = np.full(shape, 20.0)
    bg_rate_sys_err = np.full(shape, 2.0)
    exposure_factor = np.full(shape, 1.0)
    ena_count = np.full(shape, 250.0)

    # Set NaN in one calibration product's uncertainty at position [0,0,0,0,0]
    # The other calibration product is valid, so result should be finite
    stat_uncert[0, 0, 0, 0, 0] = np.nan

    # Set NaN in both calibration products at position [0,1,:,0,0]
    # Since ALL products have NaN, result should be NaN (due to min_count=1)
    stat_uncert[0, 1, 0, 0, 0] = np.nan
    stat_uncert[0, 1, 1, 0, 0] = np.nan

    # Set NaN in sys_err for one product at position [0,0,0,1,0]
    sys_err[0, 0, 0, 1, 0] = np.nan

    # Set NaN in sys_err for both products at position [0,1,:,1,0]
    sys_err[0, 1, 0, 1, 0] = np.nan
    sys_err[0, 1, 1, 1, 0] = np.nan

    dim_names = list(coords.keys())
    test_ds = xr.Dataset(
        {
            "ena_intensity": xr.DataArray(intensity, dims=dim_names),
            "ena_intensity_stat_uncert": xr.DataArray(stat_uncert, dims=dim_names),
            "bg_intensity_sys_err": xr.DataArray(sys_err, dims=dim_names),
            "ena_signal_rates": xr.DataArray(signal_rates, dims=dim_names),
            "bg_rate": xr.DataArray(bg_rate, dims=dim_names),
            "bg_rate_sys_err": xr.DataArray(bg_rate_sys_err, dims=dim_names),
            "exposure_factor": xr.DataArray(exposure_factor, dims=dim_names),
            "ena_count": xr.DataArray(ena_count, dims=dim_names),
        }
    )

    geom_factors = xr.DataArray(
        np.ones((2, 2)), dims=["esa_energy_step", "calibration_prod"]
    )

    esa_energies = xr.DataArray(np.array([1.0, 2.0]), dims=["esa_energy_step"])

    result_ds = combine_calibration_products(
        with_gain_config_dim(test_ds), geom_factors, esa_energies
    )

    # Test 1: When one product has NaN stat_uncert, result should be finite
    # (skipna=True uses the valid value from the other product)
    assert np.isfinite(result_ds["ena_intensity_stat_uncert"].values[0, 0, 0, 0])

    # Test 2: When ALL products have NaN stat_uncert, result should be NaN
    # (min_count=1 ensures at least one valid value is needed)
    assert np.isnan(result_ds["ena_intensity_stat_uncert"].values[0, 1, 0, 0])

    # Test 3: When one product has NaN sys_err, result should be finite
    assert np.isfinite(result_ds["bg_intensity_sys_err"].values[0, 0, 1, 0])

    # Test 4: When ALL products have NaN sys_err, result should be NaN
    assert np.isnan(result_ds["bg_intensity_sys_err"].values[0, 1, 1, 0])


# =============================================================================
# PSET PROCESSING TESTS
# =============================================================================


@pytest.fixture
def mock_pset_dataset():
    """Create a mock PSET dataset for testing process_single_pset."""
    n_spin_bins = 10
    n_energy = 3
    n_cal_prod = 2

    coords = {
        "epoch": [0],
        "esa_energy_step": [1, 2, 3],
        "calibration_prod": [1, 2],
        "spin_angle_bin": np.arange(n_spin_bins),
    }

    # exposure_times has dims: epoch, esa_energy_step,
    # spin_angle_bin (no calibration_prod)
    exposure_shape = (1, n_energy, n_spin_bins)
    # Other variables have all dims
    full_shape = (1, n_energy, n_cal_prod, n_spin_bins)

    pset = xr.Dataset(
        {
            "esa_energy_step_label": xr.DataArray(
                np.array(["1", "2", "3"]), dims=["esa_energy_step"]
            ),
            # Variables that get renamed by l1c_to_l2_var_mapping
            "exposure_times": xr.DataArray(
                np.ones(exposure_shape) * 100.0,
                dims=["epoch", "esa_energy_step", "spin_angle_bin"],
            ),
            "background_rates": xr.DataArray(
                np.ones(full_shape) * 5.0,
                dims=["epoch", "esa_energy_step", "calibration_prod", "spin_angle_bin"],
            ),
            "background_rates_uncertainty": xr.DataArray(
                np.ones(full_shape) * 1.0,
                dims=["epoch", "esa_energy_step", "calibration_prod", "spin_angle_bin"],
            ),
            "counts": xr.DataArray(
                np.ones(full_shape) * 50.0,
                dims=["epoch", "esa_energy_step", "calibration_prod", "spin_angle_bin"],
            ),
            "geometric_factor": xr.DataArray(
                np.ones((1, n_energy, n_cal_prod)) * 2.0,
                dims=["epoch", "esa_energy_step", "calibration_prod"],
            ),
            "epoch_delta": xr.DataArray([1000000000], dims=["epoch"]),  # 1 second in ns
            "hae_latitude": xr.DataArray(
                np.zeros((1, n_spin_bins)), dims=["epoch", "spin_angle_bin"]
            ),
            "hae_longitude": xr.DataArray(
                np.linspace(0, 360, n_spin_bins).reshape(1, -1),
                dims=["epoch", "spin_angle_bin"],
            ),
        },
        coords=coords,
    )
    return pset


@mock.patch("imap_processing.hi.hi_l2.calculate_ram_mask")
@mock.patch("imap_processing.hi.hi_l2.add_spacecraft_position_and_velocity_to_pset")
def test_process_single_pset_renames_variables(
    mock_add_velocity, mock_calc_ram_mask, mock_pset_dataset
):
    """Test that process_single_pset renames L1C variables to L2 names."""
    # Mock the external functions to avoid needing SPICE kernels
    mock_add_velocity.side_effect = lambda ds: ds
    mock_calc_ram_mask.side_effect = lambda ds: ds.assign(
        ram_mask=xr.zeros_like(ds["hae_longitude"], dtype=bool)
    )

    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")
    energy_kev = xr.DataArray([0.5, 0.75, 1.1], dims=["esa_energy_step"])

    result = process_single_pset(
        mock_pset_dataset,
        0,
        energy_kev,
        descriptor,
        vars_to_exposure_time_average=set(),
    )

    # Check that variables were renamed
    assert "exposure_factor" in result
    assert "bg_rate" in result
    assert "bg_rate_sys_err" in result
    assert "ena_count" in result
    # esa_energy_step_label isn't used in L2
    assert "esa_energy_step_label" not in result
    # Gain-dependent variables are labeled with the PSET's gain_config_id;
    # gain-independent backgrounds are not
    for var in ["ena_count", "exposure_factor", "geometric_factor"]:
        np.testing.assert_array_equal(result[var]["gain_config_id"], [0])
    assert "gain_config_id" not in result["bg_rate"].dims
    # Original names should not exist
    assert "exposure_times" not in result
    assert "background_rates" not in result
    assert "background_rates_uncertainty" not in result
    assert "counts" not in result


@mock.patch("imap_processing.hi.hi_l2.calculate_ram_mask")
@mock.patch("imap_processing.hi.hi_l2.add_spacecraft_position_and_velocity_to_pset")
def test_process_single_pset_adds_obs_date(
    mock_add_velocity, mock_calc_ram_mask, mock_pset_dataset
):
    """Test that process_single_pset adds obs_date variable."""
    mock_add_velocity.side_effect = lambda ds: ds
    mock_calc_ram_mask.side_effect = lambda ds: ds.assign(
        ram_mask=xr.zeros_like(ds["hae_longitude"])
    )

    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")
    energy_kev = xr.DataArray([0.5, 0.75, 1.1], dims=["esa_energy_step"])

    result = process_single_pset(
        mock_pset_dataset,
        0,
        energy_kev,
        descriptor,
        vars_to_exposure_time_average=set(),
    )

    assert "obs_date" in result
    # obs_date should be the midpoint of the epoch (epoch + epoch_delta/2)
    expected_mid_time = (
        mock_pset_dataset["epoch"].values[0] + 500000000
    )  # half of 1 second
    assert result["obs_date"].values.flat[0] == expected_mid_time


@mock.patch("imap_processing.hi.hi_l2.calculate_ram_mask")
@mock.patch("imap_processing.hi.hi_l2.add_spacecraft_position_and_velocity_to_pset")
def test_process_single_pset_exposure_time_weighting(
    mock_add_velocity, mock_calc_ram_mask, mock_pset_dataset
):
    """Test that variables are multiplied by exposure_factor for weighted averaging."""
    mock_add_velocity.side_effect = lambda ds: ds
    mock_calc_ram_mask.side_effect = lambda ds: ds.assign(
        ram_mask=xr.zeros_like(ds["hae_longitude"])
    )

    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")
    energy_kev = xr.DataArray([0.5, 0.75, 1.1], dims=["esa_energy_step"])

    # bg_rate should be multiplied by exposure_factor
    result = process_single_pset(
        mock_pset_dataset,
        0,
        energy_kev,
        descriptor,
        vars_to_exposure_time_average={"bg_rate"},
    )

    # bg_rate was 5.0, exposure_factor is 100.0, so result should be 500.0
    assert np.allclose(result["bg_rate"].values, 500.0)
    # geometric_factor (2.0) is always weighted, and gains a spin_angle_bin dim
    assert "spin_angle_bin" in result["geometric_factor"].dims
    assert np.allclose(result["geometric_factor"].values, 200.0)


@mock.patch("imap_processing.hi.hi_l2.calculate_ram_mask")
@mock.patch("imap_processing.hi.hi_l2.add_spacecraft_position_and_velocity_to_pset")
def test_process_single_pset_calls_velocity_and_ram_mask(
    mock_add_velocity, mock_calc_ram_mask, mock_pset_dataset
):
    """Test that spacecraft velocity and ram mask functions are called."""
    mock_add_velocity.side_effect = lambda ds: ds.assign(
        sc_velocity_x=xr.DataArray([1.0], dims=["epoch"])
    )
    mock_calc_ram_mask.side_effect = lambda ds: ds.assign(
        ram_mask=xr.zeros_like(ds["hae_longitude"])
    )

    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")
    energy_kev = xr.DataArray([0.5, 0.75, 1.1], dims=["esa_energy_step"])

    result = process_single_pset(
        mock_pset_dataset,
        0,
        energy_kev,
        descriptor,
        vars_to_exposure_time_average=set(),
    )

    # Both functions should have been called
    mock_add_velocity.assert_called_once()
    mock_calc_ram_mask.assert_called_once()
    # Check that their outputs are in the result
    assert "sc_velocity_x" in result
    assert "ram_mask" in result


@mock.patch("imap_processing.hi.hi_l2.apply_compton_getting_correction")
@mock.patch("imap_processing.hi.hi_l2.calculate_ram_mask")
@mock.patch("imap_processing.hi.hi_l2.add_spacecraft_position_and_velocity_to_pset")
def test_process_single_pset_applies_cg_for_hf_frame(
    mock_add_velocity, mock_calc_ram_mask, mock_apply_cg, mock_pset_dataset
):
    """Test that CG correction is applied for heliocentric frame."""
    mock_add_velocity.side_effect = lambda ds: ds
    mock_calc_ram_mask.side_effect = lambda ds: ds.assign(
        ram_mask=xr.zeros_like(ds["exposure_factor"])
    )
    mock_apply_cg.side_effect = lambda ds, energies: ds.assign(
        energy_sc=xr.full_like(ds["exposure_factor"], 1000.0)
    )

    # Use hf (heliocentric frame) descriptor
    descriptor = MapDescriptor.from_string("h90-ena-h-hf-nsp-full-gcs-6deg-3mo")
    energy_kev = xr.DataArray([0.5, 0.75, 1.1], dims=["esa_energy_step"])

    result = process_single_pset(
        mock_pset_dataset,
        0,
        energy_kev,
        descriptor,
        vars_to_exposure_time_average=set(),
    )

    # CG correction should have been called for hf frame
    mock_apply_cg.assert_called_once()
    assert "energy_sc" in result


@mock.patch("imap_processing.hi.hi_l2.apply_compton_getting_correction")
@mock.patch("imap_processing.hi.hi_l2.calculate_ram_mask")
@mock.patch("imap_processing.hi.hi_l2.add_spacecraft_position_and_velocity_to_pset")
def test_process_single_pset_no_cg_for_sf_frame(
    mock_add_velocity, mock_calc_ram_mask, mock_apply_cg, mock_pset_dataset
):
    """Test that CG correction is NOT applied for spacecraft frame."""
    mock_add_velocity.side_effect = lambda ds: ds
    mock_calc_ram_mask.side_effect = lambda ds: ds.assign(
        ram_mask=xr.zeros_like(ds["exposure_factor"])
    )

    # Use sf (spacecraft frame) descriptor
    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")
    energy_kev = xr.DataArray([0.5, 0.75, 1.1], dims=["esa_energy_step"])

    _ = process_single_pset(
        mock_pset_dataset,
        0,
        energy_kev,
        descriptor,
        vars_to_exposure_time_average=set(),
    )

    # CG correction should NOT have been called for sf frame
    mock_apply_cg.assert_not_called()


# =============================================================================
# CALCULATE ALL RATES AND INTENSITIES TESTS
# =============================================================================


@pytest.fixture
def mock_map_dataset_for_rates():
    """Create a mock map dataset for testing calculate_all_rates_and_intensities.

    This fixture includes the ESA energy data (energy_delta_minus, energy_delta_plus,
    energy coordinate) that would normally be added by create_sky_map_from_psets.
    """
    # ESA energy data (would be added by create_sky_map_from_psets)
    bandpass_fwhm = np.array([0.1, 0.15, 0.2])
    energy_delta = bandpass_fwhm / 2
    energy_kev = np.array([0.5, 0.75, 1.1])

    coords = {
        "epoch": [0],
        "esa_energy_step": [1, 2, 3],
        "calibration_prod": [1, 2],
        "longitude": np.arange(4),
        "latitude": np.arange(2),
        # Energy as auxiliary coordinate indexed by esa_energy_step
        "energy": ("esa_energy_step", energy_kev),
    }
    shape = (1, 3, 2, 4, 2)
    exposure_shape = (1, 3, 4, 2)  # no calibration_prod dim

    map_ds = xr.Dataset(
        {
            "ena_count": xr.DataArray(
                np.ones(shape) * 100.0, dims=list(coords.keys())[:5]
            ),
            "exposure_factor": xr.DataArray(
                np.ones(exposure_shape) * 10.0,
                dims=["epoch", "esa_energy_step", "longitude", "latitude"],
            ),
            "bg_rate": xr.DataArray(np.ones(shape) * 2.0, dims=list(coords.keys())[:5]),
            "bg_rate_sys_err": xr.DataArray(
                np.ones(shape) * 0.5, dims=list(coords.keys())[:5]
            ),
            "geometric_factor": xr.DataArray(
                np.ones(shape) * 1e-3, dims=list(coords.keys())[:5]
            ),
            "obs_date": xr.DataArray(
                np.ones(exposure_shape) * 1e18,
                dims=["epoch", "esa_energy_step", "longitude", "latitude"],
            ),
            "esa_energy_step_label": xr.DataArray(
                ["1", "2", "3"], dims=["esa_energy_step"]
            ),
            # ESA energy data added by create_sky_map_from_psets
            "energy_delta_minus": xr.DataArray(energy_delta, dims=["esa_energy_step"]),
            "energy_delta_plus": xr.DataArray(energy_delta, dims=["esa_energy_step"]),
        },
        coords=coords,
    )
    return with_gain_config_dim(map_ds)


def test_calculate_all_rates_and_intensities_basic(
    mock_map_dataset_for_rates, anc_path_dict
):
    """Test basic functionality of calculate_all_rates_and_intensities."""
    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")

    result = calculate_all_rates_and_intensities(
        mock_map_dataset_for_rates,
        anc_path_dict,
        descriptor,
    )

    # Check that intensities were calculated
    assert "ena_intensity" in result
    assert "ena_intensity_stat_uncert" in result
    assert "ena_intensity_sys_err" in result


def test_calculate_all_rates_and_intensities_renames_energy_coord(
    mock_map_dataset_for_rates, anc_path_dict
):
    """Test that esa_energy_step is renamed to energy."""
    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")

    result = calculate_all_rates_and_intensities(
        mock_map_dataset_for_rates,
        anc_path_dict,
        descriptor,
    )

    # energy coordinate should exist
    assert "energy" in result.coords
    # esa_energy_step should not exist as a coordinate
    assert "esa_energy_step" not in result.coords
    # esa_energy_step_label should be dropped
    assert "esa_energy_step_label" not in result


def test_calculate_all_rates_and_intensities_preserves_energy_deltas(
    mock_map_dataset_for_rates, anc_path_dict
):
    """Test that energy delta variables are preserved through calculation."""
    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")

    # Get the original energy deltas from the input dataset
    original_deltas = mock_map_dataset_for_rates["energy_delta_minus"].values.copy()

    result = calculate_all_rates_and_intensities(
        mock_map_dataset_for_rates,
        anc_path_dict,
        descriptor,
    )

    # Energy delta variables should be present and unchanged
    assert "energy_delta_minus" in result
    assert "energy_delta_plus" in result
    np.testing.assert_array_almost_equal(
        result["energy_delta_minus"].values, original_deltas
    )
    np.testing.assert_array_almost_equal(
        result["energy_delta_plus"].values, original_deltas
    )


def test_calculate_all_rates_and_intensities_adds_obs_date_range(
    mock_map_dataset_for_rates, anc_path_dict
):
    """Test that obs_date_range is added."""
    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")

    result = calculate_all_rates_and_intensities(
        mock_map_dataset_for_rates,
        anc_path_dict,
        descriptor,
    )

    # obs_date_range should be present
    assert "obs_date_range" in result


@mock.patch(
    "imap_processing.hi.hi_l2.interpolate_map_flux_to_helio_frame", autospec=True
)
def test_calculate_all_rates_and_intensities_cg_correction(
    mock_interp_flux, mock_map_dataset_for_rates, anc_path_dict
):
    """Test that CG interpolation is applied for heliocentric frame."""
    mock_interp_flux.side_effect = lambda ds, *args, **kwargs: ds

    descriptor = MapDescriptor.from_string("h90-ena-h-hf-nsp-full-gcs-6deg-3mo")

    _ = calculate_all_rates_and_intensities(
        mock_map_dataset_for_rates,
        anc_path_dict,
        descriptor,
    )

    # interpolate_map_flux_to_helio_frame should have been called for hf frame
    mock_interp_flux.assert_called_once()


@mock.patch("imap_processing.hi.hi_l2.interpolate_map_flux_to_helio_frame")
def test_calculate_all_rates_and_intensities_no_cg_for_sf(
    mock_interp_flux, mock_map_dataset_for_rates, anc_path_dict
):
    """Test that CG interpolation is NOT applied for spacecraft frame."""
    mock_interp_flux.side_effect = lambda ds, *args: ds

    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")

    _ = calculate_all_rates_and_intensities(
        mock_map_dataset_for_rates,
        anc_path_dict,
        descriptor,
    )

    # interpolate_map_flux_to_helio_frame should NOT have been called for sf frame
    mock_interp_flux.assert_not_called()


# =============================================================================
# CLEANUP INTERMEDIATE VARIABLES TESTS
# =============================================================================


def test_cleanup_intermediate_variables():
    """Test that cleanup_intermediate_variables removes expected variables."""
    # Create a dataset with intermediate variables
    ds = xr.Dataset(
        {
            "bg_rate": xr.DataArray([1, 2, 3], dims=["x"]),
            "bg_rate_sys_err": xr.DataArray([0.1, 0.2, 0.3], dims=["x"]),
            "energy_sc": xr.DataArray([4, 5, 6], dims=["x"]),
            "geometric_factor": xr.DataArray([1, 1, 1], dims=["x"]),
            "ena_signal_rates": xr.DataArray([7, 8, 9], dims=["x"]),
            "ena_signal_rate_stat_unc": xr.DataArray([0.1, 0.2, 0.3], dims=["x"]),
            "ena_intensity": xr.DataArray([10, 20, 30], dims=["x"]),
            "exposure_factor": xr.DataArray([100, 200, 300], dims=["x"]),
        }
    )

    result = cleanup_intermediate_variables(ds)

    # Intermediate variables should be removed
    assert "energy_sc" not in result
    assert "geometric_factor" not in result
    assert "ena_signal_rates" not in result
    assert "ena_signal_rate_stat_unc" not in result

    # Non-intermediate variables should remain. bg_rate/bg_rate_sys_err are now
    # final output variables, not intermediates.
    assert "ena_intensity" in result
    assert "exposure_factor" in result
    assert "bg_rate" in result
    assert "bg_rate_sys_err" in result


def test_cleanup_intermediate_variables_missing_vars():
    """Test cleanup works when some intermediate variables don't exist."""
    # Create a dataset without all intermediate variables
    ds = xr.Dataset(
        {
            "energy_sc": xr.DataArray([1, 2, 3], dims=["x"]),
            "ena_intensity": xr.DataArray([10, 20, 30], dims=["x"]),
        }
    )

    # Should not raise an error
    result = cleanup_intermediate_variables(ds)

    assert "energy_sc" not in result
    assert "ena_intensity" in result


# =============================================================================
# COMBINE MAPS TESTS
# =============================================================================


@pytest.fixture
def mock_sky_map_for_combine():
    """Create a mock RectangularSkyMap for testing combine_maps."""

    def _create_map(intensity_offset=0, exposure_offset=0):
        """Helper to create a map with configurable values."""
        descriptor = MapDescriptor.from_string("h90-ena-h-hf-nsp-full-gcs-6deg-3mo")
        sky_map = descriptor.to_empty_map()

        # Create simple test data
        shape = (1, 3, 4, 2)  # epoch, energy, lon, lat
        sky_map.data_1d = xr.Dataset(
            {
                "ena_count": xr.DataArray(
                    np.ones(shape) * (100 + intensity_offset),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "exposure_factor": xr.DataArray(
                    np.ones(shape) * (10 + exposure_offset),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "obs_date": xr.DataArray(
                    np.ones(shape) * (1e18 + intensity_offset * 1e15),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "obs_date_range": xr.DataArray(
                    np.ones(shape) * (1e14 + intensity_offset * 1e13),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "ena_intensity": xr.DataArray(
                    np.ones(shape) * (50 + intensity_offset),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "ena_intensity_stat_uncert": xr.DataArray(
                    np.ones(shape) * 5.0,
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "ena_intensity_sys_err": xr.DataArray(
                    np.ones(shape) * 2.0,
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "bg_rate": xr.DataArray(
                    np.ones(shape) * (3.0 + 0.1 * intensity_offset),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "bg_rate_sys_err": xr.DataArray(
                    np.ones(shape) * (0.5 + 0.01 * intensity_offset),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "bg_intensity_sys_err": xr.DataArray(
                    np.ones(shape) * (1.5 + 0.05 * intensity_offset),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
                "ena_intensity_calibration_sys_err": xr.DataArray(
                    np.ones(shape) * (1.0 + 0.02 * intensity_offset),
                    dims=["epoch", "energy", "longitude", "latitude"],
                ),
            },
            coords={
                "epoch": [0],
                "energy": [0.5, 0.75, 1.1],
                "longitude": np.arange(4),
                "latitude": np.arange(2),
            },
        )
        return sky_map

    return _create_map


def test_combine_maps_single_map(mock_sky_map_for_combine):
    """Test combine_maps with a single map returns it unchanged."""
    sky_map = mock_sky_map_for_combine()
    sky_maps = {"full": sky_map}

    result = combine_maps(sky_maps)

    # Should return the same map
    assert result is sky_map


def test_combine_maps_two_maps(mock_sky_map_for_combine):
    """Test combine_maps properly combines ram and anti-ram maps."""
    ram_map = mock_sky_map_for_combine(intensity_offset=0, exposure_offset=0)
    anti_map = mock_sky_map_for_combine(intensity_offset=20, exposure_offset=5)
    sky_maps = {"ram": ram_map, "anti": anti_map}

    result = combine_maps(sky_maps)

    # Check that result is a RectangularSkyMap
    assert isinstance(result, RectangularSkyMap)

    # Check additive variables
    expected_counts = 100 + 120  # 100 + (100 + 20)
    np.testing.assert_array_almost_equal(
        result.data_1d["ena_count"].values,
        np.ones_like(result.data_1d["ena_count"].values) * expected_counts,
    )

    expected_exposure = 10 + 15  # 10 + (10 + 5)
    np.testing.assert_array_almost_equal(
        result.data_1d["exposure_factor"].values,
        np.ones_like(result.data_1d["exposure_factor"].values) * expected_exposure,
    )


def test_combine_maps_intensity_weighting(mock_sky_map_for_combine):
    """Test that ena_intensity is combined with inverse-variance weighting."""
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine(intensity_offset=20)

    # Give anti map higher uncertainty (lower weight)
    anti_map.data_1d["ena_intensity_stat_uncert"] = xr.full_like(
        anti_map.data_1d["ena_intensity_stat_uncert"], 10.0
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    # Ram has uncertainty 5, anti has uncertainty 10
    # Weights: ram = 1/25 = 0.04, anti = 1/100 = 0.01
    # Weighted average: (50 * 0.04 + 70 * 0.01) / (0.04 + 0.01) = (2 + 0.7) / 0.05 = 54
    expected_intensity = (50 * 0.04 + 70 * 0.01) / (0.04 + 0.01)
    np.testing.assert_array_almost_equal(
        result.data_1d["ena_intensity"].values.flat[0],
        expected_intensity,
        decimal=5,
    )


def test_combine_maps_bg_intensity_sys_err_exposure_weighted(mock_sky_map_for_combine):
    """Test that bg_intensity_sys_err is combined with exposure weighting."""
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine()

    # Set specific sys_err and exposure_factor values
    ram_map.data_1d["bg_intensity_sys_err"] = xr.full_like(
        ram_map.data_1d["bg_intensity_sys_err"], 5.0
    )
    ram_map.data_1d["exposure_factor"] = xr.full_like(
        ram_map.data_1d["exposure_factor"], 1.0
    )
    anti_map.data_1d["bg_intensity_sys_err"] = xr.full_like(
        anti_map.data_1d["bg_intensity_sys_err"], 5.0
    )
    anti_map.data_1d["exposure_factor"] = xr.full_like(
        anti_map.data_1d["exposure_factor"], 4.0
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    # Exposure weighted sum: (5 * 1 + 5 * 4) / (1 + 4)
    expected_sys_err = 5.0
    np.testing.assert_array_almost_equal(
        result.data_1d["bg_intensity_sys_err"].values.flat[0],
        expected_sys_err,
        decimal=10,
    )


def test_combine_maps_calibration_sys_err_recomputed(mock_sky_map_for_combine):
    """Test ena_intensity_calibration_sys_err is recomputed from combined intensity.

    Rather than being exposure-weight-averaged from the ram/anti maps'
    pre-combination values, ena_intensity_calibration_sys_err should be a
    fixed percentage (CALIBRATION_UNCERTAINTY_FRACTION) of the *combined*
    ena_intensity.
    """
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine(intensity_offset=20)

    # Pre-combination calibration_sys_err values should have no bearing on
    # the result -- set them to something that would give a different answer
    # if (incorrectly) exposure-weight-averaged.
    ram_map.data_1d["ena_intensity_calibration_sys_err"] = xr.full_like(
        ram_map.data_1d["ena_intensity_calibration_sys_err"], 999.0
    )
    anti_map.data_1d["ena_intensity_calibration_sys_err"] = xr.full_like(
        anti_map.data_1d["ena_intensity_calibration_sys_err"], 999.0
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    expected_calib_sys_err = (
        CALIBRATION_UNCERTAINTY_FRACTION * result.data_1d["ena_intensity"]
    )
    np.testing.assert_allclose(
        result.data_1d["ena_intensity_calibration_sys_err"].values,
        expected_calib_sys_err.values,
    )


def test_combine_maps_sys_err_recomputed_from_combined_values(
    mock_sky_map_for_combine,
):
    """Test ena_intensity_sys_err is recomputed after combining.

    ena_intensity_sys_err should be the quadrature sum of the *combined*
    bg_intensity_sys_err and the *combined* (recomputed)
    ena_intensity_calibration_sys_err, not an exposure-weighted average of
    the ram/anti maps' pre-combination sys_err values.
    """
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine(intensity_offset=20)

    # Pre-combination ena_intensity_sys_err values should have no bearing on
    # the result.
    ram_map.data_1d["ena_intensity_sys_err"] = xr.full_like(
        ram_map.data_1d["ena_intensity_sys_err"], 999.0
    )
    anti_map.data_1d["ena_intensity_sys_err"] = xr.full_like(
        anti_map.data_1d["ena_intensity_sys_err"], 999.0
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    expected_sys_err = np.sqrt(
        result.data_1d["bg_intensity_sys_err"] ** 2
        + result.data_1d["ena_intensity_calibration_sys_err"] ** 2
    )
    np.testing.assert_allclose(
        result.data_1d["ena_intensity_sys_err"].values,
        expected_sys_err.values,
    )


def test_combine_maps_obs_date_exposure_weighted(mock_sky_map_for_combine):
    """Test that obs_date is combined with exposure weighting."""
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine()

    # Ram: obs_date=1000, exposure=10
    ram_map.data_1d["obs_date"] = xr.full_like(ram_map.data_1d["obs_date"], 1000)
    ram_map.data_1d["exposure_factor"] = xr.full_like(
        ram_map.data_1d["exposure_factor"], 10
    )

    # Anti: obs_date=2000, exposure=30
    anti_map.data_1d["obs_date"] = xr.full_like(anti_map.data_1d["obs_date"], 2000)
    anti_map.data_1d["exposure_factor"] = xr.full_like(
        anti_map.data_1d["exposure_factor"], 30
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    # Exposure-weighted average: (1000*10 + 2000*30) / (10+30) = 70000/40 = 1750
    expected_obs_date = (1000 * 10 + 2000 * 30) // 40  # Integer division

    # obs_date is cast to int64 after combining
    assert result.data_1d["obs_date"].dtype == np.int64
    np.testing.assert_array_equal(
        result.data_1d["obs_date"].values.flat[0],
        expected_obs_date,
    )


def test_combine_maps_obs_date_range(mock_sky_map_for_combine):
    """Test that obs_date_range accounts for within and between-group variance."""
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine()

    # Ram: obs_date=1000, obs_date_range=100, exposure=10
    ram_map.data_1d["obs_date"] = xr.full_like(ram_map.data_1d["obs_date"], 1000)
    ram_map.data_1d["obs_date_range"] = xr.full_like(
        ram_map.data_1d["obs_date_range"], 100
    )
    ram_map.data_1d["exposure_factor"] = xr.full_like(
        ram_map.data_1d["exposure_factor"], 10
    )

    # Anti: obs_date=2000, obs_date_range=200, exposure=30
    anti_map.data_1d["obs_date"] = xr.full_like(anti_map.data_1d["obs_date"], 2000)
    anti_map.data_1d["obs_date_range"] = xr.full_like(
        anti_map.data_1d["obs_date_range"], 200
    )
    anti_map.data_1d["exposure_factor"] = xr.full_like(
        anti_map.data_1d["exposure_factor"], 30
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    # Calculate expected combined variance
    w1, w2 = 10, 30
    sigma1, sigma2 = 100, 200
    mu1, mu2 = 1000, 2000
    total_exp = w1 + w2

    within_variance = (w1 * sigma1**2 + w2 * sigma2**2) / total_exp
    between_variance = (w1 * w2 * (mu1 - mu2) ** 2) / (total_exp**2)
    expected_range = np.sqrt(within_variance + between_variance)

    # obs_date_range is cast to int64 after combining, so compare with truncated value
    assert result.data_1d["obs_date_range"].dtype == np.int64
    np.testing.assert_array_equal(
        result.data_1d["obs_date_range"].values.flat[0],
        int(expected_range),
    )


def test_combine_maps_invalid_length():
    """Test that combine_maps raises error for invalid number of maps."""
    descriptor = MapDescriptor.from_string("h90-ena-h-hf-nsp-full-gcs-6deg-3mo")
    sky_map = descriptor.to_empty_map()

    with pytest.raises(ValueError, match="Expected 1 or 2 sky maps"):
        combine_maps({"a": sky_map, "b": sky_map, "c": sky_map})


def test_combine_maps_handles_nan_intensity(mock_sky_map_for_combine):
    """Test that combine_maps handles NaN values in ena_intensity correctly.

    When one map has NaN values and the other has valid data, the combined
    result should use the valid data rather than propagating NaN.
    This tests the fix using .fillna(0) in the weighted sum.
    """
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine(intensity_offset=20)

    # Set some positions in ram to NaN for ena_intensity
    # Use a slice to set NaN at specific positions
    ram_intensity = ram_map.data_1d["ena_intensity"].values.copy()
    ram_intensity[0, 0, 0, 0] = np.nan  # Set first position to NaN
    ram_intensity[0, 1, 2, 1] = np.nan  # Set another position to NaN
    ram_map.data_1d["ena_intensity"] = xr.DataArray(
        ram_intensity, dims=ram_map.data_1d["ena_intensity"].dims
    )

    # Anti map has valid values at all positions (intensity = 70 from offset=20)
    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    # At positions where ram had NaN, the result should use anti's value
    # Anti has intensity=70, uncertainty=5, so weight = 1/25 = 0.04
    # Ram has NaN (treated as 0), uncertainty=5, so weight = 1/25 = 0.04
    # Combined: (0 * 0.04 + 70 * 0.04) / (0.04 + 0.04) = 2.8 / 0.08 = 35
    # This is the expected behavior when ram's NaN is treated as 0

    # Verify no NaN values in the combined result at those positions
    assert np.isfinite(result.data_1d["ena_intensity"].values[0, 0, 0, 0])
    assert np.isfinite(result.data_1d["ena_intensity"].values[0, 1, 2, 1])

    # The combined value should be 70 because ram's NaN should not contribute
    expected_combined = 70.0  # (0 * 0 + 70 * 0.04) / 0.04
    np.testing.assert_almost_equal(
        result.data_1d["ena_intensity"].values[0, 0, 0, 0],
        expected_combined,
        decimal=5,
    )

    # At positions where both maps have valid data, result should be normal
    # weighted average
    # Ram=50, Anti=70, both with uncertainty=5
    # Combined: (50 * 0.04 + 70 * 0.04) / 0.08 = 4.8 / 0.08 = 60
    expected_normal = 60.0
    # Check a position that wasn't set to NaN (e.g., [0, 0, 1, 0])
    np.testing.assert_almost_equal(
        result.data_1d["ena_intensity"].values[0, 0, 1, 0],
        expected_normal,
        decimal=5,
    )


def test_combine_maps_handles_nan_uncertainties(mock_sky_map_for_combine):
    """Test that combine_maps handles NaN values in uncertainties correctly.

    When one map has NaN values in ena_intensity_stat_uncert, the weight for
    that map should be zero, so the combined result uses only the other map's
    value.
    """
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine(intensity_offset=20)

    # Set NaN in stat_uncert - should result in zero weight for that map
    ram_stat_unc = ram_map.data_1d["ena_intensity_stat_uncert"].values.copy()
    ram_stat_unc[0, 0, 0, 0] = np.nan
    ram_map.data_1d["ena_intensity_stat_uncert"] = xr.DataArray(
        ram_stat_unc, dims=ram_map.data_1d["ena_intensity_stat_uncert"].dims
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    # Combined intensity at NaN uncertainty position should use only anti's
    # value since ram has zero weight (due to NaN uncertainty)
    assert np.isfinite(result.data_1d["ena_intensity"].values[0, 0, 0, 0])
    # The result should be anti's intensity since ram has zero weight
    expected_intensity = 70.0  # anti's intensity
    np.testing.assert_almost_equal(
        result.data_1d["ena_intensity"].values[0, 0, 0, 0],
        expected_intensity,
        decimal=5,
    )

    # Combined stat_uncert should also be finite (from anti's value)
    assert np.isfinite(result.data_1d["ena_intensity_stat_uncert"].values[0, 0, 0, 0])


def test_combine_maps_handles_nan_sys_err(mock_sky_map_for_combine):
    """Test that combine_maps handles NaN values in bg_intensity_sys_err.

    NaN values in sys_err should only occur where exposure_factor is zero
    (no valid data at that pixel). When one map has NaN sys_err (with zero
    exposure) and the other has valid data, the combined result should use
    only the valid data from the map with non-zero exposure.
    """
    ram_map = mock_sky_map_for_combine()
    anti_map = mock_sky_map_for_combine()

    # Set specific sys_err and exposure values for predictable results
    ram_map.data_1d["bg_intensity_sys_err"] = xr.full_like(
        ram_map.data_1d["bg_intensity_sys_err"], 3.0
    )
    ram_map.data_1d["exposure_factor"] = xr.full_like(
        ram_map.data_1d["exposure_factor"], 10.0
    )
    anti_map.data_1d["bg_intensity_sys_err"] = xr.full_like(
        anti_map.data_1d["bg_intensity_sys_err"], 6.0
    )
    anti_map.data_1d["exposure_factor"] = xr.full_like(
        anti_map.data_1d["exposure_factor"], 20.0
    )

    # Set NaN in ram's sys_err at specific positions where exposure_factor is 0
    # This mirrors the real failure mode: NaN sys_err occurs only at pixels
    # with zero exposure
    ram_sys_err = ram_map.data_1d["bg_intensity_sys_err"].values.copy()
    ram_sys_err[0, 0, 0, 0] = np.nan
    ram_sys_err[0, 1, 2, 1] = np.nan
    ram_map.data_1d["bg_intensity_sys_err"] = xr.DataArray(
        ram_sys_err, dims=ram_map.data_1d["bg_intensity_sys_err"].dims
    )

    ram_exposure = ram_map.data_1d["exposure_factor"].values.copy()
    ram_exposure[0, 0, 0, 0] = 0.0
    ram_exposure[0, 1, 2, 1] = 0.0
    ram_map.data_1d["exposure_factor"] = xr.DataArray(
        ram_exposure, dims=ram_map.data_1d["exposure_factor"].dims
    )

    sky_maps = {"ram": ram_map, "anti": anti_map}
    result = combine_maps(sky_maps)

    # At positions where ram had NaN sys_err (and zero exposure), result should
    # be finite and equal to anti-map's value since only anti contributes
    assert np.isfinite(result.data_1d["bg_intensity_sys_err"].values[0, 0, 0, 0])
    assert np.isfinite(result.data_1d["bg_intensity_sys_err"].values[0, 1, 2, 1])

    # Expected value at NaN positions: (0 * 0 + 6 * 20) / (0 + 20) = 6.0
    # Only anti-map contributes since ram has zero exposure
    expected_sys_err_nan_pos = 6.0
    np.testing.assert_almost_equal(
        result.data_1d["bg_intensity_sys_err"].values[0, 0, 0, 0],
        expected_sys_err_nan_pos,
        decimal=10,
    )

    # At positions where both maps have valid data, result should be normal
    # exposure-weighted average: (3 * 10 + 6 * 20) / (10 + 20) = 150 / 30 = 5.0
    expected_sys_err_valid = (3 * 10 + 6 * 20) / (10 + 20)
    np.testing.assert_almost_equal(
        result.data_1d["bg_intensity_sys_err"].values[0, 0, 1, 0],
        expected_sys_err_valid,
        decimal=10,
    )


# =============================================================================
# SYSTEMATIC UNCERTAINTY ALGORITHM TESTS
# =============================================================================


def test_calculate_ena_intensity_uses_bg_rate_sys_err(
    ena_intensity_map_ds, anc_path_dict
):
    """Test that calculate_ena_intensity uses bg_rate_sys_err field.

    The systematic uncertainty should be computed from the exposure-time
    weighted average of bg_rate_sys_err, converted from rate to intensity.
    This replaces the old algorithm that computed sqrt(bg_counts)/exposure.
    """
    descriptor_str = "h90-ena-h-sf-nsp-full-gcs-6deg-3mo"
    map_descriptor = MapDescriptor.from_string(descriptor_str)

    result_ds = calculate_ena_intensity(
        ena_intensity_map_ds, anc_path_dict, map_descriptor
    )

    # Verify bg_intensity_sys_err was calculated
    assert "bg_intensity_sys_err" in result_ds

    # The sys_err should be based on bg_rate_sys_err / (geometric_factor * energy)
    # After combine_calibration_products, it's combined in quadrature across cal prods
    # We just verify it's finite and positive where expected
    sys_err = result_ds["bg_intensity_sys_err"]
    assert np.all(sys_err.values[np.isfinite(sys_err.values)] >= 0)


def test_calculate_all_rates_adds_calibration_systematic(
    mock_map_dataset_for_rates, anc_path_dict
):
    """Test that calculate_all_rates_and_intensities adds calibration systematic.

    The final systematic uncertainty should include both:
    1. Background-associated systematic (from bg_rate_sys_err)
    2. Calibration systematic (22% of intensity)

    These should be combined in quadrature.
    """
    descriptor = MapDescriptor.from_string("h90-ena-h-sf-nsp-full-gcs-6deg-3mo")

    result_ds = calculate_all_rates_and_intensities(
        mock_map_dataset_for_rates,
        anc_path_dict,
        descriptor,
    )

    # Verify ena_intensity_sys_err includes calibration systematic
    assert "ena_intensity_sys_err" in result_ds
    assert "bg_intensity_sys_err" in result_ds
    assert "ena_intensity_calibration_sys_err" in result_ds

    # The sys_err should be larger than CALIBRATION_UNCERTAINTY_FRACTION * intensity
    # because it includes both bg systematic and calibration systematic in quadrature
    intensity = result_ds["ena_intensity"]
    sys_err = result_ds["ena_intensity_sys_err"]
    bg_sys_err = result_ds["bg_intensity_sys_err"]
    calib_sys_err = result_ds["ena_intensity_calibration_sys_err"]

    # calib_sys_err should be exactly CALIBRATION_UNCERTAINTY_FRACTION of intensity
    np.testing.assert_allclose(
        calib_sys_err.values,
        CALIBRATION_UNCERTAINTY_FRACTION * intensity.values,
    )

    # The combined sys_err should be the quadrature sum of the two components
    valid_mask = (
        np.isfinite(sys_err.values)
        & np.isfinite(bg_sys_err.values)
        & np.isfinite(calib_sys_err.values)
    )
    np.testing.assert_allclose(
        sys_err.values[valid_mask],
        np.sqrt(
            bg_sys_err.values[valid_mask] ** 2 + calib_sys_err.values[valid_mask] ** 2
        ),
    )

    # Minimum expected sys_err is 22% of intensity (if bg systematic were zero)
    min_expected = CALIBRATION_UNCERTAINTY_FRACTION * np.abs(intensity)

    # Where both values are finite and intensity > 0, sys_err should be >= min_expected
    valid_mask = np.isfinite(sys_err.values) & np.isfinite(intensity.values)
    valid_mask &= intensity.values > 0
    if np.any(valid_mask):
        np.testing.assert_array_less(
            min_expected.values[valid_mask] - 1e-10,  # small tolerance
            sys_err.values[valid_mask],
            err_msg="Sys err should include calibration systematic (22% of intensity)",
        )


# =============================================================================
# GAIN CONFIGURATION COMBINATION TESTS
# =============================================================================

# Geometric factor of gain config 1 relative to gain config 0 in the
# two_gain_config_anc_path_dict fixture.
GC1_GF_SCALE = 2.5


@pytest.fixture
def two_gain_config_anc_path_dict(anc_path_dict, tmp_path):
    """Ancillary paths with a cal-prod file defining two gain configurations.

    Both gain configs define calibration products 0 and 1. Gain config 0 is
    the test cal-prod file, and gain config 1 has geometric factors
    GC1_GF_SCALE times larger.
    """
    df = CalibrationProductConfig.from_csv(anc_path_dict["cal-prod"])
    df = df.drop(columns="coincidence_type_values")
    gc1 = df.rename(index={0: 1}, level="gain_config_id")
    gc1["geometric_factor"] *= GC1_GF_SCALE
    gc1["mcp_delta_v"] += 500
    df = pd.concat([df, gc1])
    df["coincidence_type_list"] = df["coincidence_type_list"].map("|".join)
    path = tmp_path / "imap_hi_90sensor-cal-prod_20240101_v002.csv"
    df.to_csv(path)
    return {**anc_path_dict, "cal-prod": path}


def make_synthetic_pset(
    gain_config_id,
    cal_prods,
    anc_path_dict,
    intensity=100.0,
    lon_range=(0, 360),
    exposure=50.0,
    bg_rate=0.05,
    seed=None,
    esa_steps=None,
    gf_scale=1.0,
):
    """Make an L1C-like PSET observing a uniform ENA intensity.

    Counts are (intensity * gf * E + bg_rate) * exposure, with Poisson noise
    if seed is given. gf is the cal-prod geometric factor times gf_scale. Spin
    angle bins outside lon_range get zero exposure.
    ESA energy steps outside the cal-prod config get a geometric factor of 1.
    """
    n_spin_bins = 360
    esa_steps = np.arange(1, 10) if esa_steps is None else np.asarray(esa_steps)
    cal_prods = np.asarray(cal_prods)
    lon = np.arange(n_spin_bins) + 0.5
    in_range = (lon >= lon_range[0]) & (lon < lon_range[1])
    exposure_times = np.broadcast_to(
        np.where(in_range, exposure, 0.0), (1, len(esa_steps), n_spin_bins)
    ).copy()

    unmatched = np.isnan(gain_config_id)
    if unmatched:
        rate = np.zeros((1, len(esa_steps), len(cal_prods), 1))
        gf = np.full((len(esa_steps), len(cal_prods)), np.nan)
    else:
        gf = gf_scale * (
            CalibrationProductConfig.from_csv(anc_path_dict["cal-prod"])
            .loc[gain_config_id]["geometric_factor"]
            .to_xarray()
            .reindex(calibration_prod=cal_prods, esa_energy_step=esa_steps)
            .fillna(1.0)
            .transpose("esa_energy_step", "calibration_prod")
            .values
        )
        energy = (
            esa_energy_df(anc_path_dict["esa-energies"])["nominal_central_energy"]
            .reindex(esa_steps, fill_value=1.0)
            .values
        )
        rate = (intensity * gf * energy[:, np.newaxis] + bg_rate)[
            np.newaxis, :, :, np.newaxis
        ]
    counts = rate * exposure_times[:, :, np.newaxis, :]
    if seed is not None:
        counts = np.random.default_rng(seed).poisson(counts).astype(float)

    full_dims = ["epoch", "esa_energy_step", "calibration_prod", "spin_angle_bin"]
    bg_shape = (1, len(esa_steps), len(cal_prods), n_spin_bins)
    pset = xr.Dataset(
        {
            "exposure_times": (
                ["epoch", "esa_energy_step", "spin_angle_bin"],
                exposure_times,
            ),
            "counts": (full_dims, counts),
            "geometric_factor": (full_dims[:3], gf[np.newaxis]),
            "background_rates": (
                full_dims,
                np.full(bg_shape, np.nan if unmatched else bg_rate),
            ),
            "background_rates_uncertainty": (
                full_dims,
                np.full(bg_shape, np.nan if unmatched else bg_rate / 10),
            ),
            "epoch_delta": (["epoch"], [86400 * 10**9]),
            "hae_longitude": (["epoch", "spin_angle_bin"], lon[np.newaxis, :]),
            "hae_latitude": (
                ["epoch", "spin_angle_bin"],
                np.zeros((1, n_spin_bins)),
            ),
        },
        coords={
            "epoch": [0],
            "esa_energy_step": esa_steps,
            "calibration_prod": cal_prods,
            "spin_angle_bin": np.arange(n_spin_bins),
        },
        attrs={"gain_config_id": gain_config_id},
    )
    return pset


@pytest.fixture
def make_synthetic_map():
    """Run synthetic PSETs through L2 map creation and intensity calculation.

    SPICE-dependent steps are mocked: pointing set and map coordinates are
    both treated as HAE without a frame transform.
    """

    def _make_map(psets, anc_paths):
        descriptor = MapDescriptor.from_string("h90-enaraw-h-sf-nsp-full-hae-6deg-3mo")
        pset_lookup = {f"pset_{i}.cdf": pset for i, pset in enumerate(psets)}
        with (
            mock.patch(
                "imap_processing.hi.hi_l2.load_cdf",
                side_effect=lambda path: pset_lookup[path].copy(deep=True),
            ),
            mock.patch(
                "imap_processing.hi.hi_l2.add_spacecraft_position_and_velocity_to_pset",
                side_effect=lambda ds: ds,
            ),
            mock.patch(
                "imap_processing.hi.hi_l2.calculate_ram_mask",
                side_effect=lambda ds: ds.assign(
                    ram_mask=xr.ones_like(ds["hae_longitude"], dtype=bool)
                ),
            ),
            mock.patch(
                "imap_processing.ena_maps.ena_maps.geometry.frame_transform_az_el",
                side_effect=lambda et, az_el, **kwargs: az_el,
            ),
            mock.patch(
                "imap_processing.ena_maps.ena_maps.HiPointingSet.midpoint_j2000_et",
                new_callable=mock.PropertyMock,
                return_value=0.0,
            ),
        ):
            sky_maps = create_sky_map_from_psets(
                list(pset_lookup.keys()), anc_paths, descriptor
            )
        sky_map = sky_maps["full"]
        map_ds = calculate_all_rates_and_intensities(
            sky_map.data_1d, anc_paths, descriptor
        )
        # Pixel center longitudes, to select pixels by which PSETs observed them
        return map_ds.assign_coords(
            pixel_lon=("pixel", np.asarray(sky_map.az_el_points)[:, 0])
        )

    return _make_map


def test_get_pset_gain_config_id():
    """gain_config_id from the PSET attrs, NaN, or legacy PSETs without it."""
    two_gc = np.array([0, 1])
    one_gc = np.array([0])
    pset = xr.Dataset(attrs={"gain_config_id": 1})
    assert get_pset_gain_config_id(pset, two_gc) == 1
    pset.attrs["gain_config_id"] = np.nan
    assert get_pset_gain_config_id(pset, two_gc) is None
    pset.attrs["gain_config_id"] = 7
    with pytest.raises(ValueError, match="not in the cal-prod config"):
        get_pset_gain_config_id(pset, two_gc)

    # PSETs written before L1C recorded gain_config_id
    legacy_pset = xr.Dataset()
    assert get_pset_gain_config_id(legacy_pset, one_gc) == 0
    with pytest.raises(ValueError, match="no gain_config_id global attribute"):
        get_pset_gain_config_id(legacy_pset, two_gc)


def test_validate_pset_products(two_gain_config_anc_path_dict):
    """PSETs may hold a subset of the ESA steps, with calibration products in
    any order, but not products or steps the cal-prod config doesn't define."""
    anc = two_gain_config_anc_path_dict
    config = CalibrationProductConfig.from_csv(anc["cal-prod"]).cal_prod_config
    # Missing ESA step 3, calibration products out of order
    pset = make_synthetic_pset(1, [1, 0], anc, esa_steps=[1, 2, 4, 5, 6, 7, 8, 9])
    validate_pset_products(pset, config)

    with pytest.raises(ValueError, match="do not match the cal-prod config"):
        validate_pset_products(pset.sel(calibration_prod=[0]), config)

    # ESA step 12 isn't in the cal-prod config
    pset = make_synthetic_pset(1, [0, 1], anc, esa_steps=[*range(1, 10), 12])
    with pytest.raises(ValueError, match=r"esa_energy_step values \[12\]"):
        validate_pset_products(pset, config)


def test_add_gain_config_dim(two_gain_config_anc_path_dict):
    """Counts, exposure, and geometric factor get a length-1 gain_config_id dim
    after epoch; backgrounds don't."""
    pset = make_synthetic_pset(1, [0, 1], two_gain_config_anc_path_dict)
    pset = pset.rename(HiPointingSet.l1c_to_l2_var_mapping)

    result = add_gain_config_dim(pset, 1)

    assert result["ena_count"].dims == (
        "epoch",
        "gain_config_id",
        "esa_energy_step",
        "calibration_prod",
        "spin_angle_bin",
    )
    assert result["exposure_factor"].dims == (
        "epoch",
        "gain_config_id",
        "esa_energy_step",
        "spin_angle_bin",
    )
    for var in ["ena_count", "exposure_factor", "geometric_factor"]:
        np.testing.assert_array_equal(result[var]["gain_config_id"], [1])
        xr.testing.assert_equal(
            result[var].sel(gain_config_id=1, drop=True).transpose(*pset[var].dims),
            pset[var],
        )
        # The input PSET is not modified
        assert "gain_config_id" not in pset[var].dims
    assert "gain_config_id" not in result["bg_rate"].dims


def test_map_spans_all_products_when_first_pset_is_a_subset(
    two_gain_config_anc_path_dict, make_synthetic_map
):
    """A map made from one gc1 PSET missing ESA steps still has every gain
    config and ESA step; unobserved products have zero exposure."""
    anc = two_gain_config_anc_path_dict
    pset = make_synthetic_pset(1, [1, 0], anc, esa_steps=[2, 3, 4])
    map_ds = make_synthetic_map([pset], anc)

    assert map_ds["energy"].size == 9
    observed, unobserved = [1, 2, 3], [0, 4, 5, 6, 7, 8]
    assert np.all(map_ds["exposure_factor"].isel(energy=unobserved) == 0)
    assert np.all(np.isnan(map_ds["ena_intensity"].isel(energy=unobserved)))
    observed_ds = map_ds.isel(energy=observed)
    seen_pixels = (observed_ds["exposure_factor"] > 0).values
    assert seen_pixels.any()
    np.testing.assert_allclose(
        observed_ds["ena_intensity"].values[seen_pixels], 100.0, rtol=1e-10
    )


def test_psets_with_different_esa_steps(
    two_gain_config_anc_path_dict, make_synthetic_map
):
    """PSETs missing ESA steps combine in any order, and a step only one PSET
    observed gets that PSET's data alone."""
    anc = two_gain_config_anc_path_dict
    true_intensity = 100.0
    all_steps = make_synthetic_pset(
        0, [0, 1], anc, true_intensity, exposure=50.0, seed=5
    )
    missing_steps = make_synthetic_pset(
        1,
        [0, 1],
        anc,
        true_intensity,
        exposure=20.0,
        seed=6,
        esa_steps=[2, 3, 4, 5, 6, 7, 8],
    )

    result = make_synthetic_map([missing_steps, all_steps], anc)
    reversed_order = make_synthetic_map([all_steps, missing_steps], anc)
    all_steps_only = make_synthetic_map([all_steps], anc)

    for var in result.data_vars:
        np.testing.assert_allclose(
            result[var].values, reversed_order[var].values, rtol=1e-12
        )
    np.testing.assert_array_equal(result["energy"].size, 9)
    # Steps 1 and 9 come only from the all-steps PSET
    edge_steps = result.isel(energy=[0, 8])
    expected = all_steps_only.isel(energy=[0, 8])
    for var in ["ena_intensity", "ena_intensity_stat_uncert", "exposure_factor"]:
        np.testing.assert_allclose(edge_steps[var], expected[var], rtol=1e-12)
    # Both PSETs contribute exposure to the other steps
    np.testing.assert_allclose(
        result["exposure_factor"].isel(energy=4),
        all_steps_only["exposure_factor"].isel(energy=4) * 70 / 50,
    )


def test_gain_configs_combine_to_true_intensity(
    two_gain_config_anc_path_dict, make_synthetic_map
):
    """PSETs with different geometric factors viewing the same flux combine
    to the true intensity, including pixels seen by only one gain config."""
    anc = two_gain_config_anc_path_dict
    true_intensity = 100.0
    psets = [
        make_synthetic_pset(0, [0, 1], anc, true_intensity, exposure=50.0),
        make_synthetic_pset(1, [0, 1], anc, true_intensity, (0, 180), exposure=20.0),
    ]
    map_ds = make_synthetic_map(psets, anc)

    observed = map_ds["exposure_factor"].values > 0
    assert observed.any()
    np.testing.assert_allclose(
        map_ds["ena_intensity"].values[observed], true_intensity, rtol=1e-10
    )
    assert np.all(np.isnan(map_ds["ena_intensity"].values[~observed]))
    # Output has no product dims, and exposure is summed over gain configs
    for dim in ["gain_config_id", "calibration_prod"]:
        assert dim not in map_ds["ena_intensity"].dims
        assert dim not in map_ds["exposure_factor"].dims
    # bg_rate is averaged over all pointings (backgrounds are gain-independent)
    np.testing.assert_allclose(map_ds["bg_rate"].values[observed], 0.05)


def test_time_varying_geometric_factor_recovers_true_intensity(
    anc_path_dict, make_synthetic_map
):
    """PSETs of one gain config with different geometric factors give the true
    intensity in pixels that one or both of them observed.

    make_synthetic_pset computes each PSET's counts from the true intensity and
    that PSET's geometric factor. L2 only recovers the true intensity if the
    factor it divides by is the exposure-weighted mean of the factors that
    produced a pixel's counts. Relative to the cal-prod value, that is 1.0 where
    only the first PSET observed, 1.7 where only the second did, and
    (50 * 1.0 + 20 * 1.7) / 70 = 1.2 where both did.
    """
    true_intensity = 100.0
    psets = [
        make_synthetic_pset(
            0, [0, 1], anc_path_dict, true_intensity, (0, 180), exposure=50.0
        ),
        make_synthetic_pset(
            0,
            [0, 1],
            anc_path_dict,
            true_intensity,
            (90, 270),
            exposure=20.0,
            gf_scale=1.7,
        ),
    ]
    map_ds = make_synthetic_map(psets, anc_path_dict)

    lon = map_ds["pixel_lon"]
    observed = map_ds["exposure_factor"] > 0
    for region in [
        lon < 90,  # first PSET only
        (lon > 90) & (lon < 180),  # both PSETs
        (lon > 180) & (lon < 270),  # second PSET only
    ]:
        intensity = map_ds["ena_intensity"].values[(observed & region).values]
        assert intensity.size > 0
        np.testing.assert_allclose(intensity, true_intensity, rtol=1e-10)
    assert np.all(np.isnan(map_ds["ena_intensity"].values[~observed.values]))


@pytest.mark.parametrize("has_gain_config_id", [True, False])
def test_pset_without_geometric_factor_raises(
    two_gain_config_anc_path_dict, make_synthetic_map, has_gain_config_id
):
    """A PSET with no geometric_factor variable raises an error naming it."""
    anc = two_gain_config_anc_path_dict
    psets = [make_synthetic_pset(0, [0, 1], anc) for _ in range(2)]
    psets[1] = psets[1].drop_vars("geometric_factor")
    if not has_gain_config_id:
        del psets[1].attrs["gain_config_id"]
    with pytest.raises(ValueError, match=r"pset_1\.cdf is missing required geometric"):
        make_synthetic_map(psets, anc)


def test_pset_with_all_fill_geometric_factor_is_skipped(
    anc_path_dict, make_synthetic_map, caplog
):
    """A PSET with no gain_config_id attribute and only fill geometric factors
    is skipped as unmatched and changes nothing in the map. A PSET with only
    some fill geometric factors is not skipped."""
    good_pset = make_synthetic_pset(0, [0, 1], anc_path_dict, seed=7)
    good_pset["geometric_factor"][0, 0, 1] = np.nan
    fill_pset = make_synthetic_pset(0, [0, 1], anc_path_dict, intensity=0, bg_rate=0)
    fill_pset["geometric_factor"][:] = np.nan
    del fill_pset.attrs["gain_config_id"]

    result = make_synthetic_map([good_pset, fill_pset], anc_path_dict)
    assert "Skipped 1 PSETs" in caplog.text
    assert "pset_1.cdf" in caplog.text

    expected = make_synthetic_map([good_pset], anc_path_dict)
    xr.testing.assert_allclose(result, expected, rtol=1e-12)


def test_single_gain_config_pixels_match_single_config_map(
    two_gain_config_anc_path_dict, make_synthetic_map
):
    """Pixels only gc0 observed match a map made from gc0 PSETs alone."""
    anc = two_gain_config_anc_path_dict
    gc0_pset = make_synthetic_pset(0, [0, 1], anc, seed=1)
    gc1_pset = make_synthetic_pset(1, [0, 1], anc, lon_range=(0, 180), seed=2)

    combined = make_synthetic_map([gc0_pset, gc1_pset], anc)
    gc0_only = make_synthetic_map([gc0_pset], anc)

    lon = combined["pixel_lon"]
    gc0_only_pixels = combined.where(lon > 186, drop=True)
    expected = gc0_only.where(lon > 186, drop=True)
    for var in [
        "ena_intensity",
        "ena_intensity_stat_uncert",
        "bg_intensity_sys_err",
        "exposure_factor",
        "ena_count",
    ]:
        np.testing.assert_allclose(gc0_only_pixels[var], expected[var], rtol=1e-12)

    # Where both gain configs observed, adding gc1 changes the result
    both = combined.where(lon < 174, drop=True)
    assert not np.allclose(
        both["ena_intensity_stat_uncert"],
        gc0_only.where(lon < 174, drop=True)["ena_intensity_stat_uncert"],
        equal_nan=True,
    )


def test_gain_config_map_independent_of_pset_order(
    two_gain_config_anc_path_dict, make_synthetic_map
):
    """PSET order doesn't matter, and an unmatched PSET is skipped."""
    anc = two_gain_config_anc_path_dict
    gc0_pset = make_synthetic_pset(0, [0, 1], anc, seed=3)
    # Calibration products in a different order than the gc0 PSET's
    gc1_pset = make_synthetic_pset(1, [1, 0], anc, lon_range=(0, 180), seed=4)
    unmatched_pset = make_synthetic_pset(np.nan, [255], anc)

    reference = make_synthetic_map([gc0_pset, gc1_pset], anc)
    for psets in [
        [gc1_pset, gc0_pset],
        [unmatched_pset, gc1_pset, gc0_pset],
        [gc0_pset, unmatched_pset, gc1_pset],
    ]:
        result = make_synthetic_map(psets, anc)
        for var in reference.data_vars:
            np.testing.assert_allclose(
                result[var].values, reference[var].values, rtol=1e-12
            )


def test_create_sky_map_logs_unmatched_psets(
    two_gain_config_anc_path_dict, make_synthetic_map, caplog
):
    """The number of projected PSETs is logged, and skipped PSETs whose
    pointing matched no gain config are reported in one warning."""
    anc = two_gain_config_anc_path_dict
    psets = [
        make_synthetic_pset(0, [0, 1], anc),
        make_synthetic_pset(np.nan, [255], anc),
        make_synthetic_pset(1, [0, 1], anc),
    ]
    with caplog.at_level("INFO", logger="imap_processing.hi.hi_l2"):
        make_synthetic_map(psets, anc)
    assert "Projected 2 of 3 PSETs into the map." in caplog.text
    warnings = [r for r in caplog.records if r.levelname == "WARNING"]
    assert len(warnings) == 1
    assert "Skipped 1 PSETs" in warnings[0].message
    assert "pset_1.cdf" in warnings[0].message

    caplog.clear()
    with caplog.at_level("INFO", logger="imap_processing.hi.hi_l2"):
        make_synthetic_map([psets[0]], anc)
    assert "Projected 1 of 1 PSETs into the map." in caplog.text
    assert not [r for r in caplog.records if r.levelname == "WARNING"]


def test_create_sky_map_raises_when_all_psets_unmatched(
    two_gain_config_anc_path_dict, make_synthetic_map
):
    """A map whose PSETs all matched no gain config raises a clear error."""
    anc = two_gain_config_anc_path_dict
    psets = [make_synthetic_pset(np.nan, [255], anc) for _ in range(2)]
    with pytest.raises(ValueError, match="No PSETs could be projected"):
        make_synthetic_map(psets, anc)


def test_bg_intensity_sys_err_exposure_weighted_over_gain_configs():
    """bg_intensity_sys_err is an exposure-weighted average over gain configs,
    then a quadrature sum over calibration products."""
    dims = ["gain_config_id", "calibration_prod", "pixel"]
    coords = {"gain_config_id": [0, 1], "calibration_prod": [0, 1], "pixel": [0, 1]}
    # Pixel 0: both gain configs observed. Pixel 1: only gc0 observed.
    exposure = xr.DataArray([[2.0, 2.0], [1.0, 0.0]], dims=["gain_config_id", "pixel"])
    ones = xr.DataArray(np.ones((2, 2, 2)), dims=dims, coords=coords)
    # gc0 products have sys err 1, gc1 products have sys err 4
    sys_err = ones * xr.DataArray([1.0, 4.0], dims=["gain_config_id"])
    map_ds = xr.Dataset(
        {
            "ena_intensity": ones,
            "ena_intensity_stat_uncert": ones,
            "ena_signal_rates": ones,
            "ena_count": ones,
            "bg_intensity_sys_err": sys_err,
            "bg_rate": xr.DataArray([1.0, 1.0], dims=["calibration_prod"]),
            "bg_rate_sys_err": xr.DataArray([0.1, 0.1], dims=["calibration_prod"]),
            "exposure_factor": exposure,
        },
        coords=coords,
    )
    gf = xr.DataArray(
        [[1.0, 1.0], [2.5, 2.5]], dims=["gain_config_id", "calibration_prod"]
    )

    result = combine_calibration_products(map_ds, gf, xr.DataArray(1.0))

    # Pixel 0: each cal prod gets (2 * 1 + 1 * 4) / 3 = 2, so sqrt(2**2 + 2**2).
    # Pixel 1: gc1 has zero exposure, so each cal prod gets gc0's 1: sqrt(2).
    np.testing.assert_allclose(
        result["bg_intensity_sys_err"].values, [np.sqrt(8), np.sqrt(2)]
    )


def test_improved_variance_two_gain_configs():
    """Hand-computed improved variance with unequal exposure per product."""
    dims = ["gain_config_id", "calibration_prod", "pixel"]
    coords = {"gain_config_id": [0, 1], "calibration_prod": [0], "pixel": [0, 1]}
    # Pixel 0: both gain configs observed. Pixel 1: only gc0 observed.
    exposure = xr.DataArray([[2.0, 2.0], [1.0, 0.0]], dims=["gain_config_id", "pixel"])
    signal_rates = xr.DataArray(
        np.array([[10.0, 10.0], [33.0, np.nan]])[:, np.newaxis, :],
        dims=dims,
        coords=coords,
    )
    map_ds = xr.Dataset(
        {
            "ena_signal_rates": signal_rates,
            "ena_intensity": signal_rates,
            "ena_intensity_stat_uncert": xr.ones_like(signal_rates),
            "bg_rate": xr.DataArray([1.0], dims=["calibration_prod"]),
            "exposure_factor": exposure,
        },
        coords=coords,
    )
    gf = xr.DataArray([[1.0], [3.0]], dims=["gain_config_id", "calibration_prod"])
    energy = xr.DataArray(1.0)

    variance = _calculate_improved_stat_variance(map_ds, gf, energy)

    # Pixel 0: pooled rate per unit gf = (10 * 2 + 33 * 1) / (1 * 2 + 3 * 1)
    # = 10.6, so estimated rates are [10.6, 31.8] and
    # variance = (bg + rate) / (t * (gf * E)**2) = [11.6 / 2, 32.8 / 9].
    np.testing.assert_allclose(
        variance.sel(pixel=0).values.ravel(), [11.6 / 2, 32.8 / 9]
    )
    # Pixel 1: gc1 has zero exposure so it is excluded from the pooled rate
    # (10 * 2 / (1 * 2) = 10). Its variance falls back to stat_uncert**2;
    # combine_calibration_products gives it zero weight.
    np.testing.assert_allclose(variance.sel(pixel=1).values.ravel(), [11.0 / 2, 1.0])
