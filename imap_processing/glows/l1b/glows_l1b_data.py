"""Module for GLOWS L1B data products."""

import dataclasses
import logging
from dataclasses import InitVar, dataclass, field

import numpy as np
import xarray as xr
from scipy.stats import circmean, circstd

from imap_processing.glows import BAD_TIME_FLAG_NAMES, FLAG_LENGTH
from imap_processing.glows.utils.constants import TimeTuple
from imap_processing.quality_flags import GLOWSL1bFlags
from imap_processing.spice import geometry
from imap_processing.spice.geometry import (
    SpiceBody,
    SpiceFrame,
    frame_transform,
    get_instrument_mounting_az_el,
    spherical_to_cartesian,
)
from imap_processing.spice.spin import (
    get_instrument_spin_phase,
    get_spin_angle,
    get_spin_data,
)
from imap_processing.spice.time import met_to_datetime64, met_to_sclkticks, sct_to_et

logger = logging.getLogger(__name__)


@dataclass
class PipelineSettings:  # numpydoc ignore=PR02
    """
    GLOWS L1B Pipeline Settings for controlling bad-angle and bad-time flag processing.

    This class extracts pipeline settings from the JSON configuration file processed
    through GlowsAncillaryCombiner.

    Based on Section 3.12 of the GLOWS algorithm document, the pipeline settings
    file contains parameters for the ground-processing pipeline including thresholds,
    bad-time flags to be activated, bad-angle flags to be activated, and other
    processing controls.

    Parameters
    ----------
    pipeline_dataset : xr.Dataset
        Dataset from GlowsAncillaryCombiner.combined_dataset containing the
        pipeline settings data extracted from the JSON file.

    Attributes
    ----------
    active_bad_angle_flags : list[bool]
        Binary mask determining which of the 4 bad-angle flags are active:
        [is_close_to_uv_source, is_inside_excluded_region,
         is_excluded_by_instr_team, is_suspected_transient]
        Default: All flags set to True (all active).

    active_bad_time_flags : list[bool]
        Binary mask determining which bad-time flags from onboard processing
        should be used for quality control to identify "good time" L1B blocks.

    sunrise_offset : float
        Offset in hours to adjust sunrise time relative to onboard settings
        for fine-tuning the day/night boundary determination.

    sunset_offset : float
        Offset in hours to adjust sunset time relative to onboard settings
        for fine-tuning the day/night boundary determination.

    processing_thresholds : dict
        Various thresholds and parameters for ground processing pipeline
        that control sensitivity and quality criteria for L1B data processing.

    Notes
    -----
    Usage example:

    .. code-block:: python

        # Create combiner for pipeline settings file
        pipeline_combiner = GlowsAncillaryCombiner(pipeline_settings_files, end_date)

        # Create PipelineSettings object
        pipeline_settings = PipelineSettings(pipeline_combiner.combined_dataset)

        # Use the settings
        if pipeline_settings.active_bad_angle_flags[0]:  # is_close_to_uv_source
            # Process UV source exclusions
            pass
    """

    pipeline_dataset: InitVar[xr.Dataset]

    # Extracted pipeline settings attributes
    active_bad_angle_flags: list[bool] = field(init=False)
    active_bad_time_flags: list[bool] = field(init=False)
    sunrise_offset: float = field(init=False)
    sunset_offset: float = field(init=False)
    processing_thresholds: dict = field(init=False)

    # Spin angle offset correction [degrees] applied to fix positions of stars
    # seen by GLOWS. It is implemented as time dependent to handle ACS
    # adjustments applied onboard, e.g., on Jul 8th, 2026
    _spin_offset_correction_times: np.ndarray = field(init=False, repr=False)
    _spin_offset_correction_values: np.ndarray = field(init=False, repr=False)

    def __post_init__(self, pipeline_dataset: xr.Dataset) -> None:
        """
        Extract pipeline settings from the dataset.

        Parameters
        ----------
        pipeline_dataset : xr.Dataset
            Dataset containing pipeline settings data variables.
        """
        # Extract active bad-angle flags (default to all True if not present)
        _angle_flag_names = [
            "is_close_to_uv_source",
            "is_inside_excluded_region",
            "is_excluded_by_instr_team",
            "is_suspected_transient",
        ]
        if "active_bad_angle_flags" in pipeline_dataset.data_vars:
            self.active_bad_angle_flags = list(
                pipeline_dataset["active_bad_angle_flags"].values
            )
        elif any(
            f"active_bad_angle_flags_{n}" in pipeline_dataset.data_vars
            for n in _angle_flag_names
        ):
            # Flattened format from convert_json_to_dataset
            self.active_bad_angle_flags = [
                bool(pipeline_dataset[f"active_bad_angle_flags_{name}"].values)
                for name in _angle_flag_names
            ]
        else:
            # Default: all 4 bad-angle flags are active
            self.active_bad_angle_flags = [True, True, True, True]

        # Extract active bad-time flags (default to all True if not present)
        if "active_bad_time_flags" in pipeline_dataset.data_vars:
            self.active_bad_time_flags = list(
                pipeline_dataset["active_bad_time_flags"].values
            )
        elif any(
            f"active_bad_time_flags_{n}" in pipeline_dataset.data_vars
            for n in BAD_TIME_FLAG_NAMES
        ):
            # Flattened format from convert_json_to_dataset
            self.active_bad_time_flags = [
                bool(pipeline_dataset[f"active_bad_time_flags_{name}"].values)
                for name in BAD_TIME_FLAG_NAMES
            ]
        else:
            # Default: assume all bad-time flags are active
            self.active_bad_time_flags = [True] * FLAG_LENGTH

        # Extract sunrise/sunset offsets (default to 0.0 if not present)
        self.sunrise_offset = float(pipeline_dataset.get("sunrise_offset", 0.0))
        self.sunset_offset = float(pipeline_dataset.get("sunset_offset", 0.0))

        # Extract time-dependent spin-offset correction table (deg units), sorted
        # by time for the asof lookup in get_spin_offset_correction.
        if (
            "spin_offset_correction_times" in pipeline_dataset.data_vars
            and "spin_offset_correction_values" in pipeline_dataset.data_vars
        ):
            # Times are ISO 8601 strings in the JSON (e.g. "2026-07-08T15:50:00").
            # We use dtype="datetime64[s]" so np.asarray parses those strings
            # directly to the target resolution.
            times = np.asarray(
                pipeline_dataset["spin_offset_correction_times"].values,
                dtype="datetime64[s]",
            )
            values = np.asarray(
                pipeline_dataset["spin_offset_correction_values"].values, dtype=float
            )
            order = np.argsort(times)
            self._spin_offset_correction_times = times[order]
            self._spin_offset_correction_values = values[order]
        elif "spin_offset_correction" in pipeline_dataset.data_vars:
            # The deprecated scalar 'spin_offset_correction' format is no longer
            # supported. With correct dependency resolution an old-format file should
            # never reach this code, so treat it as an error rather than silently
            # applying a possibly-wrong correction to the science data.
            raise ValueError(
                "GLOWS L1B: pipeline settings use the deprecated scalar "
                "'spin_offset_correction', which is no longer supported. Provide the "
                "time-dependent 'spin_offset_correction_times'/"
                "'spin_offset_correction_values' table instead, or check that the "
                "correct pipeline-settings ancillary version is being used."
            )
        else:
            # No spin-offset correction is configured: no correction is applied
            # (0.0 at all times), but warn since this is unexpected for production
            # settings files.
            logger.warning(
                "GLOWS L1B: pipeline settings contain no spin-offset correction "
                "('spin_offset_correction_times'/'spin_offset_correction_values'); "
                "defaulting the correction to 0."
            )
            self._spin_offset_correction_times = np.array([], dtype="datetime64[s]")
            self._spin_offset_correction_values = np.array([], dtype=float)

        # Extract processing thresholds (collect all threshold-related variables)
        self.processing_thresholds = {}
        for var_name in pipeline_dataset.data_vars:
            if "threshold" in var_name.lower() or "limit" in var_name.lower():
                self.processing_thresholds[var_name] = pipeline_dataset[var_name].item()

    def get_threshold(self, suffix: str) -> float | None:
        """
        Return the threshold value whose key ends with the given suffix.

        Parameters
        ----------
        suffix : str
            The suffix to match against threshold keys.

        Returns
        -------
        return_value : float or None
            The matching threshold value, or None if no match is found.
        """
        return_value = None
        for descriptor, value in self.processing_thresholds.items():
            if descriptor.endswith(suffix):
                return_value = float(value)
                break

        return return_value

    def get_spin_offset_correction(self, time: np.datetime64) -> float:
        """
        Look up the spin-offset correction [degrees] in effect at the given time.

        Uses the table entry with the latest time that is not after ``time``
        (step-function/asof lookup): a new correction value takes effect from
        its timestamp forward until superseded by a later entry.

        Parameters
        ----------
        time : np.datetime64
            The observation time to look up the correction for.

        Returns
        -------
        float
            The spin-offset correction in effect at the given time. Falls back
            to the earliest entry's value if ``time`` precedes every entry, or
            to 0.0 if the table is empty.
        """
        if self._spin_offset_correction_times.size == 0:
            return 0.0
        index = int(
            np.searchsorted(
                self._spin_offset_correction_times,
                time.astype("datetime64[s]"),
                side="right",
            )
            - 1
        )
        index = max(index, 0)
        return float(self._spin_offset_correction_values[index])


@dataclass
class AncillaryExclusions:
    """
    Organize input ancillary files for GLOWS L1B bad-angle flag processing.

    This class holds the four types of ancillary datasets required for computing
    bad-angle flags in GLOWS L1B histogram processing. All datasets should be
    obtained from the GlowsAncillaryCombiner.combined_dataset property after
    processing the respective ancillary files.

    Attributes
    ----------
    excluded_regions : xr.Dataset
        Dataset containing excluded sky regions with ecliptic coordinates.
        Expected structure from GlowsAncillaryCombiner:
        - 'ecliptic_longitude_deg': DataArray with dimension ('epoch', 'region')
        - 'ecliptic_latitude_deg': DataArray with dimension ('epoch', 'region')

    uv_sources : xr.Dataset
        Dataset containing UV sources (stars) with coordinates and masking radii.
        Expected structure from GlowsAncillaryCombiner:
        - 'object_name': DataArray with dimension ('epoch', 'source')
        - 'ecliptic_longitude_deg': DataArray with dimension ('epoch', 'source')
        - 'ecliptic_latitude_deg': DataArray with dimension ('epoch', 'source')
        - 'angular_radius_for_masking': DataArray with dimension ('epoch', 'source')

    suspected_transients : xr.Dataset
        Dataset containing suspected transient signals with per-block masks.
        Blocks are identified by the pair (first_spin_id, last_spin_id).
        Expected structure from GlowsAncillaryCombiner:
        - 'repoint', dimensions ('epoch', 'time_block'), for information only
        - 'first_spin_id', dimensions ('epoch', 'time_block')
        - 'last_spin_id', dimensions ('epoch', 'time_block')
        - 'histogram_mask_array', dimensions ('epoch', 'time_block')

    exclusions_by_instr_team : xr.Dataset
        Dataset containing manual exclusions by instrument team with per-block masks.
        Blocks are identified by the pair (first_spin_id, last_spin_id).
        Expected structure from GlowsAncillaryCombiner:
        - 'repoint', dimensions ('epoch', 'time_block'), for information only
        - 'first_spin_id', dimensions ('epoch', 'time_block')
        - 'last_spin_id', dimensions ('epoch', 'time_block')
        - 'histogram_mask_array', dimensions ('epoch', 'time_block')

    Notes
    -----
    Usage example:

    .. code-block:: python

        # Create combiners for each ancillary file type
        excluded_regions_combiner = GlowsAncillaryCombiner(
            excluded_regions_files, end_date)
        uv_sources_combiner = GlowsAncillaryCombiner(uv_sources_files, end_date)
        suspected_transients_combiner = GlowsAncillaryCombiner(
            suspected_transients_files, end_date)
        exclusions_combiner = GlowsAncillaryCombiner(exclusions_files, end_date)

        # Create AncillaryExclusions object
        exclusions = AncillaryExclusions(
            excluded_regions=excluded_regions_combiner.combined_dataset,
            uv_sources=uv_sources_combiner.combined_dataset,
            suspected_transients=suspected_transients_combiner.combined_dataset,
            exclusions_by_instr_team=exclusions_combiner.combined_dataset
        )

        # Filter for a specific day using limit_by_day method
        day_exclusions = exclusions.limit_by_day(np.datetime64('2025-09-23'))
    """

    excluded_regions: xr.Dataset
    uv_sources: xr.Dataset
    suspected_transients: xr.Dataset
    exclusions_by_instr_team: xr.Dataset

    def limit_by_day(self, day: np.datetime64) -> "AncillaryExclusions":
        """
        Return a new AncillaryExclusions object with data filtered for a specified day.

        This method does not mutate the original object and can be called multiple times
        with different days.

        Parameters
        ----------
        day : np.datetime64
            The day to filter data for.

        Returns
        -------
        AncillaryExclusions
            New instance with data filtered for the specified day.
        """
        return AncillaryExclusions(
            excluded_regions=self.excluded_regions.sel(epoch=day, method="nearest"),
            uv_sources=self.uv_sources.sel(epoch=day, method="nearest"),
            suspected_transients=self.suspected_transients.sel(
                epoch=day, method="nearest"
            ),
            exclusions_by_instr_team=self.exclusions_by_instr_team.sel(
                epoch=day, method="nearest"
            ),
        )


class AncillaryParameters:
    """
    GLOWS L1B Ancillary Parameters for decoding ancillary histogram data points.

    This class reads from either a dict (JSON input) or an xarray Dataset (from
    GlowsAncillaryCombiner) which defines ancillary parameters. It validates to
    ensure the input has all the required parameters.

    Parameters
    ----------
    input_table : dict
        Dictionary generated from input JSON file, or xarray Dataset from
        GlowsAncillaryCombiner containing conversion table data.

    Attributes
    ----------
    version: str
        version of the ancillary file
    filter_temperature: dict
        dictionary of filter temperature parameters, with keys ["min", "max", "n_bits",
        "p01", "p02", "p03", "p04"]
    hv_voltage: dict
        dictionary of CEM voltage parameters, with keys ["min", "max", "n_bits",
        "p01", "p02", "p03", "p04"]
    spin_period: dict
        dictionary of spin period parameters, with keys ["min", "max", "n_bits"]
    spin_phase: dict
        dictionary of spin phase parameters, with keys ["min", "max", "n_bits"]
    pulse_length: dict
        dictionary of pulse length parameters, with keys ["min", "max", "n_bits",
        "p01", "p02", "p03", "p04"]
    """

    def __init__(self, input_table: dict) -> None:
        """
        Generate ancillary parameters from the given input.

        Validates parameters and will throw a KeyError if input data is incorrect.

        Parameters
        ----------
        input_table : dict
            Dictionary containing conversion parameters.
        """
        full_keys = [
            "min",
            "max",
            "n_bits",
            "p01",
            "p02",
            "p03",
            "p04",
            "physical_unit",
        ]
        spin_keys = ["min", "max", "n_bits", "physical_unit"]

        try:
            self.version = input_table["version"]
            self.filter_temperature = input_table["filter_temperature"]
            if any([key not in full_keys for key in self.filter_temperature.keys()]):
                raise KeyError("Filter temperature parameters are incorrect.")
            self.hv_voltage = input_table["hv_voltage"]
            if any([key not in full_keys for key in self.hv_voltage.keys()]):
                raise KeyError("HV voltage parameters are incorrect.")
            self.spin_period = input_table["spin_period"]
            if any([key not in spin_keys for key in self.spin_period.keys()]):
                raise KeyError("Spin period parameters are incorrect.")
            self.spin_phase = input_table["spin_phase"]
            if any([key not in spin_keys for key in self.spin_phase.keys()]):
                raise KeyError("Spin phase parameters are incorrect.")
            self.pulse_length = input_table["pulse_length"]
            if any([key not in full_keys for key in self.pulse_length.keys()]):
                raise KeyError("Pulse length parameters are incorrect.")

        except KeyError as e:
            raise KeyError(
                "GLOWS L1B Ancillary input_table does not conform to expected format."
            ) from e

    def decode(self, param_key: str, encoded_value: np.double) -> np.double:
        """
        Decode parameters using the algorithm defined in section -.

        The output parameter T_d is defined as:
        T_d = (T_e - B) / A

        where T_e is the encoded value and A and B are:
        A = (2^n - 1) / (max - min)
        B = -min * A

        Max, min, and n are defined in an ancillary data file defined by
        AncillaryParameters.

        Parameters
        ----------
        param_key : str
            The parameter to use for decoding. Should be one of "filter_temperature",
            "hv_voltage", "spin_period", "spin_phase", or "pulse_length".
        encoded_value : np.double
            The encoded value to decode.

        Returns
        -------
        decoded_value : np.double
            The decoded value.
        """
        params = getattr(self, param_key)
        # compute parameters a and b:
        param_a = (2 ** params["n_bits"] - 1) / (params["max"] - params["min"])
        param_b = -params["min"] * param_a

        return np.double((encoded_value - param_b) / param_a)

    def decode_std_dev(self, param_key: str, encoded_value: np.double) -> np.double:
        """
        Decode an encoded variance variable and compute the standard deviation.

        The decoded value of encoded_value is given by:
        variance = encoded_value / (param_a**2)

        where param_a is defined as:
        param_a = (2^n - 1) / (max - min)

        The standard deviation is then the square root of the variance.

        Parameters
        ----------
        param_key : str
            The parameter to use for decoding. Should be one of "filter_temperature",
            "hv_voltage", "spin_period", "spin_phase", or "pulse_length".
        encoded_value : np.double
            The encoded variance to decode.

        Returns
        -------
        std_dev : np.double
            The standard deviation of the encoded value.
        """
        params = getattr(self, param_key)
        # compute parameters a and b:
        param_a = (2 ** params["n_bits"] - 1) / (params["max"] - params["min"])

        variance = encoded_value / (param_a**2)

        return np.double(np.sqrt(variance))


@dataclass
class DirectEventL1B:
    """
    GLOWS L1B direct event data product.

    This class uses dataclass "InitVar" types which are only used to create the
    output dataclass and not used beyond the __post_init__ function. These attributes
    represent data variables that are present in L1A but not passed on in the same form
    to L1B.

    Attributes
    ----------
    direct_events: np.ndarray
        4d array consisting of [seconds, subseconds, pulse_length, is_multi_event],
        which is the DirectEvent structure from L1A. This is used to generate
        direct_event_glows_times and direct_event_pulse_lengths.
    seq_count_in_pkts_file: int
        Sequence count in the input file, passed from L1A
    unique_identifier: str
        YYYY-MM-DDThh:mm:ss based on IMAP UTC time
    number_of_de_packets: InitVar[np.double]
        Number of DE packets in the block, passed in from L1A.
        TODO: Missing from algorithm document, double check that this should be in L1B
    imap_time_last_pps: np.double
        Last PPS in IMAP clock format. Copied from imap_sclk_last_pps in L1A,
         In seconds.
    glows_time_last_pps: np.double
        Last PPS in GLOWS clock format. Created from glows_sclk_last_pps and
        glows_ssclk_last_pps in L1A. In seconds, with subseconds as decimal.
    glows_ssclk_last_pps: InitVar[np.double]
        Subseconds of the last PPS in GLOWS clock format. Used to update
        glows_time_last_pps.
    imap_time_next_pps: np.double
        Next PPS in IMAP clock format. Copied from imap_slck_next_pps in L1A.
        In seconds.
    catbed_heater_active: InitVar[np.double]
        Flag for catbed heater
    spin_period_valid: InitVar[np.double]
        Flag for valid spin period
    spin_phase_at_next_pps_valid: InitVar[np.double]
        Flag for valid spin phase at next PPS
    spin_period_source: InitVar[np.double]
        Source of spin period flag
    spin_period: np.double
        Spin period in seconds, decoded from ancillary data
    spin_phase_at_next_pps: np.double
        Spin phase at the next PPS in degrees, decoded from ancillary data
    number_of_completed_spins: int
        Number of completed spins in the block, passed from L1A
    filter_temperature: np.double
        Filter temperature in Celsius degrees, decoded from ancillary data
    hv_voltage: np.double
        CEM voltage in volts, decoded from ancillary data
    glows_time_on_pps_valid: InitVar[np.double]
        Flag for valid GLOWS time on PPS, ends up in flags array
    time_status_valid: InitVar[np.double]
        Flag for valid time status, ends up in flags array
    housekeeping_valid: InitVar[np.double]
        Flag for valid housekeeping, ends up in flags array
    is_pps_autogenerated: InitVar[np.double]
        Flag for autogenerated PPS, ends up in flags array
    hv_test_in_progress: InitVar[np.double]
        Flag for HV test in progress, ends up in flags array
    pulse_test_in_progress: InitVar[np.double]
        Flag for pulse test in progress, ends up in flags array
    memory_error_detected: InitVar[np.double]
        Flag for memory error detected, ends up in flags array
    ancillary_parameters: InitVar[AncillaryParameters]
        The ancillary parameters for decoding DE data
    flags: ndarray
        array of flags for extra information, per histogram. This is assembled from
        L1A variables.
    direct_event_glows_times: ndarray
        array of times for direct events, GLOWS clock, subseconds as decimal part of
        float. From direct_events.
    direct_event_pulse_lengths: ndarray
        array of pulse lengths [μs] for direct events. From direct_events
    pkts_file_name
        Name of the input CCSDS packets file
    """

    direct_events: InitVar[np.ndarray]
    seq_count_in_pkts_file: np.double  # Passed from L1A
    # unique_identifier: str = field(init=False)
    number_of_de_packets: np.double  # TODO Is this required in L1B?
    imap_time_last_pps: np.double
    glows_time_last_pps: np.double
    # Added to the end of glows_time_last_pps as subseconds
    glows_ssclk_last_pps: InitVar[int]
    imap_time_next_pps: np.double
    catbed_heater_active: InitVar[np.double]
    spin_period_valid: InitVar[np.double]
    spin_phase_at_next_pps_valid: InitVar[np.double]
    spin_period_source: InitVar[np.double]
    spin_period: np.double
    spin_phase_at_next_pps: np.double
    number_of_completed_spins: np.double
    filter_temperature: np.double
    hv_voltage: np.double
    glows_time_on_pps_valid: InitVar[np.double]
    time_status_valid: InitVar[np.double]
    housekeeping_valid: InitVar[np.double]
    is_pps_autogenerated: InitVar[np.double]
    hv_test_in_progress: InitVar[np.double]
    pulse_test_in_progress: InitVar[np.double]
    memory_error_detected: InitVar[np.double]
    ancillary_parameters: InitVar[AncillaryParameters]
    # The following variables are created from the InitVar data
    de_flags: np.ndarray | None = field(init=False, default=None)
    # TODO: First two values of DE are sec/subsec
    direct_event_glows_times: np.ndarray | None = field(init=False, default=None)
    # 3rd value is pulse length
    direct_event_pulse_lengths: np.ndarray | None = field(init=False, default=None)
    # TODO: where does the multi-event flag go?

    def __post_init__(
        self,
        direct_events: np.ndarray,
        glows_ssclk_last_pps: int,
        catbed_heater_active: np.double,
        spin_period_valid: np.double,
        spin_phase_at_next_pps_valid: np.double,
        spin_period_source: np.double,
        glows_time_on_pps_valid: np.double,
        time_status_valid: np.double,
        housekeeping_valid: np.double,
        is_pps_autogenerated: np.double,
        hv_test_in_progress: np.double,
        pulse_test_in_progress: np.double,
        memory_error_detected: np.double,
        ancillary_parameters: AncillaryParameters,
    ) -> None:
        """
        Generate the L1B data for direct events using the inputs from InitVar.

        Parameters
        ----------
        direct_events : np.ndarray
            Direct events.
        glows_ssclk_last_pps : int
            Glows subsecond clock for the last PPS.
        catbed_heater_active : np.double
            Flag if the catbed heater is active.
        spin_period_valid : np.double
            Valid spin period.
        spin_phase_at_next_pps_valid : np.double
            Flag indicating if the next spin phase is valid.
        spin_period_source : np.double
            Spin period source.
        glows_time_on_pps_valid : np.double
            Flag indicating if the glows time is valid.
        time_status_valid : np.double
            Flag indicating if time status is valid.
        housekeeping_valid : np.double
            Flag indicating if housekeeping is valid.
        is_pps_autogenerated : np.double
            Flag indicating if the PPS is autogenerated.
        hv_test_in_progress : np.double
            Flag indicating if a HV (high voltage) test is in progress.
        pulse_test_in_progress : np.double
           Flag indicating if a pulse test is in progress.
        memory_error_detected : np.double
            Flag indicating if a memory error is detected.
        ancillary_parameters : AncillaryParameters
            The ancillary parameters for decoding DE data.
        """
        self.direct_event_glows_times, self.direct_event_pulse_lengths = (
            self.process_direct_events(direct_events)
        )

        # TODO: double check that this time is in unix time and is the correct variable
        # TODO: This cannot be in the data because it's a string, put it in the
        #  attributes
        # self.unique_identifier = np.datetime_as_string(
        #     np.datetime64(int(self.imap_time_last_pps), "ns"), "s"
        # )
        self.glows_time_last_pps = TimeTuple(
            int(self.glows_time_last_pps), glows_ssclk_last_pps
        ).to_seconds()

        # Use passed-in ancillary parameters instead of loading from file
        self.filter_temperature = ancillary_parameters.decode(
            "filter_temperature", self.filter_temperature
        )
        self.hv_voltage = ancillary_parameters.decode("hv_voltage", self.hv_voltage)
        self.spin_period = ancillary_parameters.decode("spin_period", self.spin_period)

        self.spin_phase_at_next_pps = ancillary_parameters.decode(
            "spin_phase", self.spin_phase_at_next_pps
        )

        self.de_flags = np.array(
            [
                catbed_heater_active,
                spin_period_valid,
                spin_phase_at_next_pps_valid,
                spin_period_source,
                glows_time_on_pps_valid,
                time_status_valid,
                housekeeping_valid,
                is_pps_autogenerated,
                hv_test_in_progress,
                pulse_test_in_progress,
                memory_error_detected,
            ]
        )

    @staticmethod
    def process_direct_events(direct_events: np.ndarray) -> tuple:
        """
        Will process direct events data, separating out the time flags and pulse length.

        Parameters
        ----------
        direct_events : np.ndarray
            Direct event data from L1A, with shape (n, 4) where n is the number of
            direct events.

        Returns
        -------
        (times, pulse_lengths) : tuple
            Tuple of two np.ndarrays, the first being the times of the direct events
            and the second being the pulse lengths. Both of shape (n,).
        """
        times = np.zeros((direct_events.shape[0],))
        pulse_lengths = np.zeros((direct_events.shape[0],))
        for index, de in enumerate(direct_events):
            times[index] = TimeTuple(de[0], de[1]).to_seconds()
            pulse_lengths[index] = de[2]

        return times, pulse_lengths


@dataclass
class HistogramL1B:
    """
    GLOWS L1B histogram data product, generated from GLOWS L1A histogram data product.

    All the spice attributes come from the SPICE kernels and are not initialized.
    Other variables are initialized as their encoded or unprocessed values, and then
    decoded or processed in the __post_init__ method.

    IMPORTANT: The order of the fields inherited from L1A must match the order of the
    fields in the DataSet created in decom_glows.py.

    Attributes
    ----------
    histogram
        array of block-accumulated count numbers
    seq_count_in_pkts_file: int
    first_spin_id: int
        The start ID
    last_spin_id: int
        The ID of the previous spin
    flags_set_onboard: int
    is_generated_on_ground: int
    number_of_spins_per_block
        nblock
    unique_block_identifier
        YYYY-MM-DDThh:mm:ss based on IMAP UTC time
    number_of_bins_per_histogram
        nbin
    number_of_events
        total number of events/counts in histogram
    imap_spin_angle_bin_cntr
        IMAP spin angle ψ for bin centers
    filter_temperature_average
        block-averaged value, decoded to Celsius degrees using Eq. (47)
    filter_temperature_std_dev
        standard deviation (1 sigma), decoded to Celsius degrees using Eq. (51)
    hv_voltage_average
        block-averaged value, decoded to volts using Eq. (47)
    hv_voltage_std_dev
        standard deviation (1 sigma), decoded to volts using Eq. (51)
    spin_period_average
        block-averaged onboard value, decoded to seconds using Eq. (47)
    spin_period_std_dev
        standard deviation (1 sigma), decoded to seconds using Eq. (51)
    pulse_length_average
        block-averaged value, decoded to μs using Eq. (47)
    pulse_length_std_dev
    standard deviation (1 sigma), decoded to μs using Eq. (51)
    glows_start_time
        GLOWS clock, subseconds as decimal part of float
    glows_time_offset
        GLOWS clock, subseconds as decimal part of float
    imap_start_time
        IMAP clock, subseconds as decimal part of float
    imap_time_offset
        IMAP clock, subseconds as decimal part of float
    histogram_flag_array
        flags for bad-time information per bin, consisting of [is_close_to_uv_source,
        is_inside_excluded_region, is_excluded_by_instr_team, is_suspected_transient]
    spin_period_ground_average
        block-averaged value computed on ground
    spin_period_ground_std_dev
        standard deviation (1 sigma)
    position_angle_offset_average
        block-averaged value in degrees
    position_angle_offset_std_dev
        standard deviation (1 sigma)
    spin_axis_orientation_std_dev
        standard deviation( 1 sigma): ∆λ, ∆φ for ⟨λ⟩, ⟨φ⟩
    spin_axis_orientation_average
        block-averaged spin-axis ecliptic longitude ⟨λ⟩ and latitude ⟨φ⟩ in degrees
    spacecraft_location_average
        block-averaged Cartesian ecliptic coordinates ⟨X⟩, ⟨Y ⟩, ⟨Z⟩ [km] of IMAP
    spacecraft_location_std_dev
        standard deviations (1 sigma) ∆X, ∆Y , ∆Z for ⟨X⟩, ⟨Y ⟩, ⟨Z⟩
    spacecraft_velocity_average
        block-averaged values ⟨VX⟩, ⟨VY⟩, ⟨VZ⟩ [km/s] of IMAP velocity components
        (Cartesian ecliptic frame)
    spacecraft_velocity_std_dev
        standard deviations (1 sigma) ∆VX , ∆VY , ∆VZ for ⟨VX ⟩, ⟨VY ⟩, ⟨VZ ⟩
    flags
        flags for extra information, per histogram. This should be a human-readable
        structure.
    """

    histogram: np.ndarray
    seq_count_in_pkts_file: int
    first_spin_id: int
    last_spin_id: int
    flags_set_onboard: int  # TODO: this should be renamed in L1B
    is_generated_on_ground: int
    number_of_spins_per_block: int
    number_of_bins_per_histogram: int
    number_of_events: int
    filter_temperature_average: np.double
    filter_temperature_variance: InitVar[np.double]
    filter_temperature_std_dev: np.double = field(init=False)
    hv_voltage_average: np.double
    hv_voltage_variance: InitVar[np.double]
    hv_voltage_std_dev: np.double = field(init=False)
    spin_period_average: np.double
    spin_period_variance: InitVar[np.double]
    spin_period_std_dev: np.double = field(init=False)
    pulse_length_average: np.double
    pulse_length_variance: InitVar[np.double]
    pulse_length_std_dev: np.double = field(init=False)
    imap_start_time: np.double  # No conversion needed from l1a->l1b
    imap_time_offset: np.double  # No conversion needed from l1a->l1b
    glows_start_time: np.double  # No conversion needed from l1a->l1b
    glows_time_offset: np.double  # No conversion needed from l1a->l1b
    unique_block_identifier: str = field(init=False)
    imap_spin_angle_bin_cntr: np.ndarray = field(init=False)  # Same size as bins
    histogram_flag_array: np.ndarray = field(init=False)
    # These two are retrieved from spin data
    spin_period_ground_average: np.double = field(init=False)
    spin_period_ground_std_dev: np.double = field(init=False)
    position_angle_offset_average: np.double = field(init=False)  # from SPICE
    position_angle_offset_std_dev: np.double = field(init=False)  # from SPICE
    spin_axis_orientation_std_dev: np.ndarray = field(init=False)  # from SPICE
    spin_axis_orientation_average: np.ndarray = field(init=False)  # from SPICE
    spacecraft_location_average: np.ndarray = field(init=False)  # from SPICE
    spacecraft_location_std_dev: np.ndarray = field(init=False)  # from SPICE
    spacecraft_velocity_average: np.ndarray = field(init=False)  # from SPICE
    spacecraft_velocity_std_dev: np.ndarray = field(init=False)  # from SPICE
    flags: np.ndarray = field(init=False)
    ancillary_exclusions: InitVar[AncillaryExclusions]
    ancillary_parameters: InitVar[AncillaryParameters]
    pipeline_settings: InitVar[PipelineSettings]
    daily_total_counts_average: InitVar[np.double]
    daily_total_counts_std_dev: InitVar[np.double]
    # TODO:
    # - Determine a good way to output flags as "human readable"
    # - Bad angle algorithm using SPICE locations
    # - Move ancillary file to AWS

    def __post_init__(
        self,
        filter_temperature_variance: np.double,
        hv_voltage_variance: np.double,
        spin_period_variance: np.double,
        pulse_length_variance: np.double,
        ancillary_exclusions: AncillaryExclusions,
        ancillary_parameters: AncillaryParameters,
        pipeline_settings: PipelineSettings,
        daily_total_counts_average: np.double,
        daily_total_counts_std_dev: np.double,
    ) -> None:
        """
        Will process data.

        The input variance values are used to calculate the output standard deviation.

        Parameters
        ----------
        filter_temperature_variance : numpy.double
            Encoded filter temperature variance.
        hv_voltage_variance : numpy.double
            Encoded HV voltage variance.
        spin_period_variance : numpy.double
            Encoded spin period variance.
        pulse_length_variance : numpy.double
            Encoded pulse length variance.
        ancillary_exclusions : AncillaryExclusions
            Ancillary exclusions data for bad-angle flag processing.
        ancillary_parameters : AncillaryParameters
            Ancillary parameters for decoding histogram data.
        pipeline_settings : PipelineSettings
            Pipeline settings for processing thresholds and flags.
        daily_total_counts_average : numpy.double
            Mean of total histogram counts across daytime L1A blocks for the day,
            used for the is_beyond_daily_statistical_error flag.
        daily_total_counts_std_dev : numpy.double
            Standard deviation of total histogram counts across daytime L1A blocks
            for the day, used for the is_beyond_daily_statistical_error flag.
        """
        # self.histogram_flag_array = np.zeros((2,))
        day = met_to_datetime64(self.imap_start_time)

        # Add SPICE related variables
        self.update_spice_parameters(pipeline_settings.get_spin_offset_correction(day))
        # Calculate the spin angle bin center using actual histogram length from L1A
        n_bins = len(self.histogram)
        phi = (np.arange(n_bins, dtype=np.float64) + 0.5) / n_bins
        self.imap_spin_angle_bin_cntr = phi * 360.0

        # TODO: This should probably be an AWS file
        # TODO Pass in AncillaryParameters object instead of reading here.

        self.filter_temperature_average = ancillary_parameters.decode(
            "filter_temperature", self.filter_temperature_average
        )
        self.filter_temperature_std_dev = ancillary_parameters.decode_std_dev(
            "filter_temperature", filter_temperature_variance
        )

        self.hv_voltage_average = ancillary_parameters.decode(
            "hv_voltage", self.hv_voltage_average
        )
        self.hv_voltage_std_dev = ancillary_parameters.decode_std_dev(
            "hv_voltage", hv_voltage_variance
        )
        self.spin_period_average = ancillary_parameters.decode(
            "spin_period", self.spin_period_average
        )
        self.spin_period_std_dev = ancillary_parameters.decode_std_dev(
            "spin_period", spin_period_variance
        )
        self.pulse_length_average = ancillary_parameters.decode(
            "pulse_length", self.pulse_length_average
        )
        self.pulse_length_std_dev = ancillary_parameters.decode_std_dev(
            "pulse_length", pulse_length_variance
        )

        # get the data for the correct day
        day_exclusions = ancillary_exclusions.limit_by_day(day)

        # Generate ISO datetime string using SPICE functions
        datetime64_time = met_to_datetime64(self.imap_start_time)
        self.unique_block_identifier = np.datetime_as_string(datetime64_time, "s")
        # Initialize histogram flag array: [is_close_to_uv_source,
        # is_inside_excluded_region, is_excluded_by_instr_team,
        # is_suspected_transient] x 3600 bins
        self.histogram_flag_array = self._compute_histogram_flag_array(day_exclusions)
        self.flags = self.compute_flags(
            pipeline_settings, daily_total_counts_average, daily_total_counts_std_dev
        )

    def update_spice_parameters(self, spin_offset_correction: float = 0.0) -> None:
        """
        Update SPICE parameters based on the current state.

        Parameters
        ----------
        spin_offset_correction : float
            Spin angle offset [degrees] in effect for this block's time, looked up
            from the (time-dependent) pipeline settings and added to
            position_angle_offset_average to correct a systematic bias in observed
            star positions. Default: 0.0.
        """
        data_start_met = self.imap_start_time
        data_end_met = np.double(self.imap_start_time) + np.double(
            self.imap_time_offset
        )
        data_start_time_et = sct_to_et(met_to_sclkticks(data_start_met))
        data_end_time_et = sct_to_et(met_to_sclkticks(data_end_met))

        time_range = np.arange(data_start_time_et, data_end_time_et)

        # Calculate spin period
        # ---------------------
        spin_data = get_spin_data(use_corrected_spin_start=False)
        # select spin data within the range from data start time to end time
        spin_data = spin_data[
            (spin_data["spin_start_met"] >= data_start_met)
            & (spin_data["spin_start_met"] <= data_end_met)
        ]

        self.spin_period_ground_average = np.average(spin_data["spin_period_sec"])
        self.spin_period_ground_std_dev = np.std(spin_data["spin_period_sec"])

        # Calculate position angle offset
        # --------------------------------
        angle_offset = 360 - get_spin_angle(
            get_instrument_spin_phase(
                self.imap_start_time,
                instrument=geometry.SpiceFrame.IMAP_GLOWS,
                use_corrected_spin_start=False,
            ),
            degrees=True,
        )
        self.position_angle_offset_average = np.double(angle_offset) + np.double(
            spin_offset_correction
        )
        self.position_angle_offset_std_dev = np.double(
            0.0
        )  # Set to zero per algorithm document

        # Calculate spin axis orientation

        spin_axis_all_times = geometry.cartesian_to_spherical(
            geometry.frame_transform(
                time_range,
                np.array([0, 0, 1]),
                SpiceFrame.IMAP_SPACECRAFT,
                SpiceFrame.ECLIPJ2000,
            ),
        )
        # Calculate circular statistics for longitude (wraps around)
        # Convert to radians for use with circular statistics methods
        spin_axis_all_times = np.radians(spin_axis_all_times)
        lon_mean = circmean(spin_axis_all_times[..., 1], low=0, high=2 * np.pi)
        lon_std = circstd(spin_axis_all_times[..., 1], low=0, high=2 * np.pi)
        lat_mean = circmean(spin_axis_all_times[..., 2], low=-np.pi, high=np.pi)
        lat_std = circstd(spin_axis_all_times[..., 2], low=-np.pi, high=np.pi)
        # Convert circular statistics to degrees and store
        self.spin_axis_orientation_average = np.degrees(np.array([lon_mean, lat_mean]))
        self.spin_axis_orientation_std_dev = np.degrees(np.array([lon_std, lat_std]))

        # Calculate spacecraft location and velocity
        # ------------------------------------------
        # imap_state returns [x, y, z, vx, vy, vz].
        # First three columns for position and last three for velocity.
        imap_state = geometry.imap_state(
            et=time_range, ref_frame=SpiceFrame.ECLIPJ2000, observer=SpiceBody.SUN
        )
        position = imap_state[:, :3]
        velocity = imap_state[:, 3:]
        # average and standard deviation over time (rows)
        self.spacecraft_location_average = np.average(position, axis=0)
        self.spacecraft_location_std_dev = np.std(position, axis=0)
        self.spacecraft_velocity_average = np.average(velocity, axis=0)
        self.spacecraft_velocity_std_dev = np.std(velocity, axis=0)

    def output_data(self) -> tuple:
        """
        Output the L1B DataArrays as a tuple.

        It is faster to return the values like this than to use to_dict() from
        dataclasses.

        Returns
        -------
        tuple
            A tuple containing each attribute value in the class.
        """
        return tuple(getattr(self, out.name) for out in dataclasses.fields(self))

    @staticmethod
    def deserialize_flags(raw: int) -> np.ndarray[int]:
        """
        Deserialize the flags into a list.

        Parameters
        ----------
        raw : int
            16 bit integer containing the on-board flags to deserialize.

        Returns
        -------
        flags : np.ndarray
            Array of flags as a boolean.
        """
        # there are only 10 flags in the on-board flag array, additional flags are added
        # later.
        flags: np.ndarray[bool] = np.array(
            [bool((raw >> i) & 1) for i in range(10)], dtype=bool
        )

        return flags

    def compute_flags(
        self,
        pipeline_settings: PipelineSettings,
        daily_total_counts_average: np.double,
        daily_total_counts_std_dev: np.double,
    ) -> np.ndarray:
        """
        Compute the 17 bad-time flags for this histogram.

        Parameters
        ----------
        pipeline_settings : PipelineSettings
            Pipeline settings containing processing thresholds.
        daily_total_counts_average : numpy.double
            Mean of total histogram counts across daytime L1A blocks for the day.
        daily_total_counts_std_dev : numpy.double
            Standard deviation of total histogram counts across daytime L1A blocks
            for the day.

        Returns
        -------
        flags : numpy.ndarray
            Array of shape (FLAG_LENGTH,) with dtype uint8. 1 = good, 0 = bad.
        """
        # Section 12.3.1 of the Algorithm Document: onboard generated bad-time flags.
        # Flags are "stored in a 16-bit integer field.
        onboard_flags: np.ndarray = (
            1 - self.deserialize_flags(int(self.flags_set_onboard))
        ).astype(np.uint8)

        # Section 12.3.2 of the Algorithm Document: ground processing flags: flag 1.
        # Informs if the histogram was generated on-board or on the ground.
        # Flag 1 = onboard.
        is_generated_on_ground = np.uint8(1 - int(self.is_generated_on_ground))

        # Section 12.3.2 of the Algorithm Document: ground processing flags: flag 2.
        # Checks if a histogram's total count is far from the daily average. The check
        # is disabled (always good) when the n-sigma thresholds are absent or negative,
        # or when no daytime blocks were available to build the daily reference (NaN).
        n_sigma_lower = pipeline_settings.get_threshold("n_sigma_threshold_lower")
        n_sigma_upper = pipeline_settings.get_threshold("n_sigma_threshold_upper")
        if (
            n_sigma_lower is not None
            and n_sigma_upper is not None
            and n_sigma_lower >= 0
            and n_sigma_upper >= 0
            and not np.isnan(daily_total_counts_average)
            and not np.isnan(daily_total_counts_std_dev)
        ):
            lower_bound = (
                daily_total_counts_average - n_sigma_lower * daily_total_counts_std_dev
            )
            upper_bound = (
                daily_total_counts_average + n_sigma_upper * daily_total_counts_std_dev
            )
            # number_of_events equals the sum of the histogram's valid bins.
            is_beyond_daily_statistical_error = np.uint8(
                lower_bound <= self.number_of_events <= upper_bound
            )
        else:
            # Disabled
            is_beyond_daily_statistical_error = np.uint8(1)

        # Section 12.3.2 of the Algorithm Document: ground processing flags: flag 3-7.
        # (1=good, 0=bad).
        temp_threshold = pipeline_settings.get_threshold(
            "std_dev_threshold__celsius_deg"
        )
        hv_threshold = pipeline_settings.get_threshold("std_dev_threshold__volt")
        spin_std_threshold = pipeline_settings.get_threshold("std_dev_threshold__sec")
        pulse_threshold = pipeline_settings.get_threshold("std_dev_threshold__usec")

        is_temp_ok = np.uint8(self.filter_temperature_std_dev <= temp_threshold)
        is_hv_ok = np.uint8(self.hv_voltage_std_dev <= hv_threshold)
        is_spin_std_ok = np.uint8(self.spin_period_std_dev <= spin_std_threshold)
        is_pulse_ok = np.uint8(self.pulse_length_std_dev <= pulse_threshold)

        # TODO: listed as TBC in Algorithm Document.
        # Placeholder for now.
        is_beyond_background_error = np.uint8(1)

        ground_flags = np.array(
            [
                is_generated_on_ground,
                is_beyond_daily_statistical_error,
                is_temp_ok,
                is_hv_ok,
                is_spin_std_ok,
                is_pulse_ok,
                is_beyond_background_error,
            ],
            dtype=np.uint8,
        )

        return np.concatenate([onboard_flags, ground_flags])

    @staticmethod
    def calculate_look_vectors_dps(
        imap_spin_angle_bin_cntr: np.ndarray, position_angle_offset_average: np.double
    ) -> np.ndarray:
        """
        Calculate the look direction vectors in DPS frame for a histogramming block.

        Parameters
        ----------
        imap_spin_angle_bin_cntr : numpy.ndarray
            Array of shape (3600) representing the centers of the spin angle bins.
        position_angle_offset_average : float
            Effective offset angle defined in section 10.6 of the algorithm document,
            i.e. Angle from GLOWS instrument to spin angle 0 in DPS frame.

        Returns
        -------
        look_vecs_dps : numpy.ndarray
            Array of shape (nbin, 3) representing the look directions in DPS frame
            for each of the bins.
        """
        azimuth = (
            imap_spin_angle_bin_cntr - position_angle_offset_average + 360.0
        ) % 360.0

        # Instrument pointing direction in the DPS frame.
        az_el = get_instrument_mounting_az_el(SpiceFrame.IMAP_GLOWS)
        elevation = az_el[1]

        spherical = np.stack(
            [np.ones_like(azimuth), azimuth, np.full_like(azimuth, elevation)],
            axis=-1,
        )  # (nbin, 3)

        # Convert to unit cartesian vectors.
        look_vecs_dps = spherical_to_cartesian(spherical)  # (nbin, 3)

        return look_vecs_dps

    def flag_uv_and_excluded(self, exclusions: AncillaryExclusions) -> tuple:
        """
        Create boolean mask where True means bin is within radius of UV source.

        Parameters
        ----------
        exclusions : AncillaryExclusions
            Ancillary exclusions data filtered for the current day.

        Returns
        -------
        close_to_uv_source : np.ndarray
            Boolean mask for uv source.
        inside_excluded_region : np.ndarray
            Boolean mask for inside excluded region.
        """
        data_start_time_et = sct_to_et(met_to_sclkticks(self.imap_start_time))

        # Calculate unit cartesian vectors in DPS.
        look_vecs_dps = self.calculate_look_vectors_dps(
            self.imap_spin_angle_bin_cntr, self.position_angle_offset_average
        )

        # Transform unit cartesian vectors to ECLIPJ2000 frame.
        look_vecs_ecl = frame_transform(
            data_start_time_et,
            look_vecs_dps,
            SpiceFrame.IMAP_DPS,
            SpiceFrame.ECLIPJ2000,
            # This is for cases in which a histogram falls in a 2-min ck gap.
            # DPS CK coverage intentionally doesn't include the
            # repointing transition period.
            allow_spice_noframeconnect=True,
        )

        # UV source vectors.
        uv_longitude = exclusions.uv_sources[
            "ecliptic_longitude_deg"
        ].values  # (n_src,)
        uv_latitude = exclusions.uv_sources["ecliptic_latitude_deg"].values  # (n_src,)
        uv_radius = np.deg2rad(
            exclusions.uv_sources["angular_radius_for_masking"].values
        )

        uv_spherical = np.stack(
            [np.ones_like(uv_longitude), uv_longitude, uv_latitude],
            axis=-1,
        )  # (n_src, 3): (r, azimuth, elevation) in degrees

        uv_vecs = spherical_to_cartesian(uv_spherical)  # (n_src, 3)

        # Dot product of unit vectors gives cos(separation_angle) for each
        # histogram bin vs. each UV source -> shape (nbin, n_src).
        # (nbin, 3) @ (3, n_src) -> (nbin, n_src)
        # If dot product -> 1 the two vectors point in almost
        # the same direction and needs mask.
        # If dot product -> 0 the two directions are perpendicular on the sky.
        uv_cos_sep = look_vecs_ecl @ uv_vecs.T  # (nbin, n_src)
        # Determine if the pixel is too close to any of the source radii.
        close_to_uv_source = np.any(
            uv_cos_sep >= np.cos(uv_radius)[None, :], axis=1
        )  # (nbin,)

        # Excluded region pixel centers.
        region_longitude = exclusions.excluded_regions[
            "ecliptic_longitude_deg"
        ].values  # (n_region,)
        region_latitude = exclusions.excluded_regions[
            "ecliptic_latitude_deg"
        ].values  # (n_region,)

        region_spherical = np.stack(
            [np.ones_like(region_longitude), region_longitude, region_latitude],
            axis=-1,
        )  # (n_region, 3)

        region_vecs = spherical_to_cartesian(region_spherical)  # (n_region, 3)

        # (nbin, 3) @ (3, n_region) -> (nbin, n_region)
        region_cos_sep = look_vecs_ecl @ region_vecs.T

        # Flag any bin whose pointing direction falls within half a bin width
        # (0.1° / 2 = 0.05°) of an excluded sky direction.
        half_bin_rad = np.deg2rad(0.1 / 2)

        inside_excluded_region = np.any(
            region_cos_sep >= np.cos(half_bin_rad), axis=1
        )  # (nbin,)

        return close_to_uv_source, inside_excluded_region

    def flag_from_mask_dataset(self, mask_dataset: xr.Dataset) -> np.ndarray:
        """
        Look up the per-bin boolean mask for this histogram block.

        Parameters
        ----------
        mask_dataset : xr.Dataset
            Dataset with ``first_spin_id``, ``last_spin_id`` and
            ``histogram_mask_array`` variables indexed by ``time_block``.

        Returns
        -------
        mask : np.ndarray
            Boolean array of shape (n_bins,). True where the bin is flagged.
        """
        # Blocks are identified by the pair (first_spin_id, last_spin_id);
        # first_spin_id alone is not always unique. If the list has more than one
        # entry for this block, the union of their masks is used.
        match = np.where(
            (mask_dataset["first_spin_id"].values == self.first_spin_id)
            & (mask_dataset["last_spin_id"].values == self.last_spin_id)
        )[0]
        mask: np.ndarray = np.zeros(len(self.histogram), dtype=bool)
        for index in match:
            # Parse the "0"/"1" character string into a boolean array
            mask_str = mask_dataset["histogram_mask_array"].values[index]
            if len(mask_str) != len(mask):
                raise ValueError(
                    f"Histogram mask has {len(mask_str)} bins; expected {len(mask)}"
                )
            mask |= np.array(list(mask_str)) == "1"
        return mask

    def _compute_histogram_flag_array(
        self, exclusions: AncillaryExclusions
    ) -> np.ndarray:
        """
        Compute the histogram flag array for bad-angle flags.

        Creates a (4, 3600) array where each row represents a different flag type:
        - Row 0: is_close_to_uv_source
        - Row 1: is_inside_excluded_region
        - Row 2: is_excluded_by_instr_team
        - Row 3: is_suspected_transient

        Parameters
        ----------
        exclusions : AncillaryExclusions
            Ancillary exclusions data filtered for the current day.

        Returns
        -------
        np.ndarray
            Array of shape (4, 3600) with bad-angle flags for each bin.
        """
        histogram_flags: np.ndarray = np.full(
            (4, len(self.histogram)),
            GLOWSL1bFlags.NONE.value,
            dtype=np.uint8,
        )

        close_to_uv_source, inside_excluded_region = self.flag_uv_and_excluded(
            exclusions
        )

        # close if within radius of any UV source
        histogram_flags[0][close_to_uv_source] |= (
            GLOWSL1bFlags.IS_CLOSE_TO_UV_SOURCE.value
        )

        # inside if within half bin width of any excluded region center
        histogram_flags[1][inside_excluded_region] |= (
            GLOWSL1bFlags.IS_INSIDE_EXCLUDED_REGION.value
        )

        # bins excluded by the instrument team for the matching histogram block
        excluded_by_instr = self.flag_from_mask_dataset(
            exclusions.exclusions_by_instr_team
        )
        histogram_flags[2][excluded_by_instr] |= (
            GLOWSL1bFlags.IS_EXCLUDED_BY_INSTR_TEAM.value
        )

        # bins flagged as suspected transients for the matching histogram block
        suspected_transient = self.flag_from_mask_dataset(
            exclusions.suspected_transients
        )
        histogram_flags[3][suspected_transient] |= (
            GLOWSL1bFlags.IS_SUSPECTED_TRANSIENT.value
        )

        return histogram_flags
