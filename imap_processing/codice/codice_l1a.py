"""CoDICE L1A processing functions."""

import datetime
import logging
import os

import numpy as np
import xarray as xr
from imap_data_access import ProcessingInputCollection

from imap_processing import imap_module_directory
from imap_processing.cdf.imap_cdf_manager import ImapCdfAttributes
from imap_processing.codice.codice_l1a_de import l1a_direct_event
from imap_processing.codice.codice_l1a_hi_counters_aggregated import (
    l1a_hi_counters_aggregated,
)
from imap_processing.codice.codice_l1a_hi_counters_singles import (
    l1a_hi_counters_singles,
)
from imap_processing.codice.codice_l1a_hi_omni import l1a_hi_omni
from imap_processing.codice.codice_l1a_hi_priority import l1a_hi_priority
from imap_processing.codice.codice_l1a_hi_sectored import l1a_hi_sectored
from imap_processing.codice.codice_l1a_lo_counters_aggregated import (
    l1a_lo_counters_aggregated,
)
from imap_processing.codice.codice_l1a_lo_counters_singles import (
    l1a_lo_counters_singles,
)
from imap_processing.codice.codice_l1a_lo_priority import l1a_lo_priority
from imap_processing.codice.codice_l1a_lo_species import l1a_lo_species
from imap_processing.codice.constants import CODICEAPID
from imap_processing.codice.utils import process_by_table_id
from imap_processing.quality_flags import ImapCodiceL1aFlags
from imap_processing.utils import packet_file_to_datasets

logger = logging.getLogger(__name__)


def process_l1a(  # noqa: PLR0912
    dependency: ProcessingInputCollection,
) -> list[xr.Dataset]:
    """
    Process L1A data based on descriptor and dependencies.

    Parameters
    ----------
    dependency : ProcessingInputCollection
        Collection of processing inputs required for L1A processing.

    Returns
    -------
    list[xarray.Dataset]
        List of processed L1A datasets generated from available APIDs.
    """
    # Get science data which is L0 packet file
    science_file = dependency.get_file_paths(data_type="l0")[0]
    # TODO get the exact time the FSW changed on january 29 and relabel the xml file
    # On January 29, 2026, the CoDICE flight software was updated to a new version.
    # This update included changes to the packet definitions.
    start_date = datetime.datetime.strptime(
        os.path.basename(science_file).split("_")[4], "%Y%m%d"
    )  # Extract the date from the filename
    path = imap_module_directory / "codice/packet_definitions/"
    if start_date >= datetime.datetime(2026, 1, 29):
        xtce_file = path / "imap_codice_packet-definition_20260129_v001.xml"
    else:
        xtce_file = path / "imap_codice_packet-definition_20250101_v001.xml"

    datasets_by_apid = packet_file_to_datasets(
        science_file,
        xtce_file,
    )
    # Initialize hk dataset
    datasets = []
    rts_ds = None
    for apid in datasets_by_apid:
        if apid not in [CODICEAPID.COD_LO_PHA, CODICEAPID.COD_HI_PHA]:
            # Get LUT file. Direct events do not need LUT
            lut_file = dependency.get_file_paths(descriptor="l1a-sci-lut")
            lut_file = lut_file[0]
        if apid == CODICEAPID.COD_LO_SW_SPECIES_COUNTS:
            logger.info("Processing Lo SW Species Counts")
            datasets.append(
                process_by_table_id(datasets_by_apid[apid], lut_file, l1a_lo_species)
            )
        elif apid == CODICEAPID.COD_HI_OMNI_SPECIES_COUNTS:
            datasets.append(
                process_by_table_id(datasets_by_apid[apid], lut_file, l1a_hi_omni)
            )
        elif apid == CODICEAPID.COD_HI_SECT_SPECIES_COUNTS:
            logger.info("Processing Hi Sectored Species Counts")
            datasets.append(
                process_by_table_id(datasets_by_apid[apid], lut_file, l1a_hi_sectored)
            )
        elif apid == CODICEAPID.COD_HI_PHA:
            logger.info("Processing Direct Events for Hi")
            datasets.append(l1a_direct_event(datasets_by_apid[apid], apid=apid))
        elif apid == CODICEAPID.COD_LO_PHA:
            logger.info("Processing Direct Events for Lo")
            datasets.append(l1a_direct_event(datasets_by_apid[apid], apid=apid))
        elif apid in [
            CODICEAPID.COD_LO_SW_PRIORITY_COUNTS,
            CODICEAPID.COD_LO_NSW_PRIORITY_COUNTS,
        ]:
            logger.info(f"Processing {apid} Priority Counts")
            datasets.append(
                process_by_table_id(datasets_by_apid[apid], lut_file, l1a_lo_priority)
            )
        elif apid == CODICEAPID.COD_HI_INST_COUNTS_PRIORITIES:
            logger.info("Processing Hi Priority Counts")
            datasets.append(
                process_by_table_id(datasets_by_apid[apid], lut_file, l1a_hi_priority)
            )
        elif apid == CODICEAPID.COD_HI_INST_COUNTS_AGGREGATED:
            logger.info("Processing Hi Counters aggregated")
            datasets.append(
                process_by_table_id(
                    datasets_by_apid[apid], lut_file, l1a_hi_counters_aggregated
                )
            )
        elif apid == CODICEAPID.COD_HI_INST_COUNTS_SINGLES:
            logger.info("Processing Hi Counters singles")
            datasets.append(
                process_by_table_id(
                    datasets_by_apid[apid], lut_file, l1a_hi_counters_singles
                )
            )
        elif apid == CODICEAPID.COD_LO_INST_COUNTS_AGGREGATED:
            logger.info("Processing Lo Counters aggregated")
            datasets.append(
                process_by_table_id(
                    datasets_by_apid[apid], lut_file, l1a_lo_counters_aggregated
                )
            )
        elif apid == CODICEAPID.COD_LO_INST_COUNTS_SINGLES:
            logger.info("Processing Lo Counters singles")
            datasets.append(
                process_by_table_id(
                    datasets_by_apid[apid], lut_file, l1a_lo_counters_singles
                )
            )
        elif apid == CODICEAPID.COD_RTS:
            logger.info("Processing l1a RTS data")
            rts_ds = datasets_by_apid[apid]
            cdf_attrs = ImapCdfAttributes()
            cdf_attrs.add_instrument_global_attrs("codice")
            rts_ds.attrs.update(cdf_attrs.get_global_attributes("imap_codice_l1a_rts"))
            datasets.append(rts_ds)
        elif apid == CODICEAPID.COD_NHK:
            logger.info("Processing l1a housekeeping data")
            cdf_attrs = ImapCdfAttributes()
            cdf_attrs.add_instrument_global_attrs("codice")
            hk_l1a_ds = datasets_by_apid[apid]
            hk_l1a_ds.attrs.update(
                cdf_attrs.get_global_attributes("imap_codice_l1a_hskp")
            )
            datasets.append(hk_l1a_ds)

            # l1b processing needs to re-run packet file to datasets to do the
            # housekeeping engineering unit conversions based on the packet definitions
            # We only do this if there are any housekeeping packets that need it so we
            # don't process unnecessarily here.
            logger.info("Processing l1b housekeeping data")
            l1b_ds = packet_file_to_datasets(
                science_file,
                xtce_file,
                use_derived_value=True,
            )[apid]
            l1b_ds.attrs.update(cdf_attrs.get_global_attributes("imap_codice_l1b_hskp"))
            datasets.append(l1b_ds)

    # Add quality flags to each science dataset.
    if rts_ds is not None:
        flags = calculate_quality_flags(rts_ds)
        rts_epochs = rts_ds.epoch.values
    else:
        flags = None
        rts_epochs = None
        logger.warning(
            "No L1A RTS data. Unable to calculate quality flags for science datasets."
        )
    print(datasets)
    add_quality_flags_to_science_datasets(flags, rts_epochs, datasets)
    print(datasets)
    return datasets


def calculate_quality_flags(rts_dataset: xr.Dataset) -> np.ndarray:
    """
    Calculate quality flags from the L1A RTS dataset.

    If any of the COD_RTS.RTS_ID_XX variables have any equal to 7-13,
    the gain test is active and the GAIN_TEST flag is set for that record. If any
    have 28 or 29, then the MCP current is active and MCP_CURRENT flag is set for
    that record.

    Parameters
    ----------
    rts_dataset : xarray.Dataset
        The L1A RTS dataset containing macro status information.

    Returns
    -------
    flags : numpy.ndarray
        Quality flags (uint8), one per housekeeping record.
    """
    # Collect all variables that start with "rts_id_".
    # These variables indicate the macro status.
    rts_vars = [var for var in list(rts_dataset.data_vars) if "rts_id_" in var]
    macro_status = rts_dataset[rts_vars]
    # Ensure they are np.uint32
    macro_status = macro_status.astype(np.uint32)
    flags = np.full(rts_dataset.epoch.shape, ImapCodiceL1aFlags.NONE, dtype=np.uint8)

    # Any of values 7 through 13 set means there is a gain test in progress.
    gain_test_active = (
        ((macro_status >= 7) & (macro_status <= 13)).to_array("rts_var").any("rts_var")
    )
    flags[gain_test_active.values] |= np.uint8(ImapCodiceL1aFlags.GAIN_TEST)

    # Either bit 28 or 29 set means there is a MCP current.
    mcp_current_active = (
        ((macro_status == 28) | (macro_status == 29)).to_array("rts_var").any("rts_var")
    )
    flags[mcp_current_active.values] |= np.uint8(ImapCodiceL1aFlags.MCP_CURRENT)

    logger.info(
        f"Flagged {np.sum(gain_test_active.values)} RTS epochs for active gain testing."
        f"Flagged {np.sum(mcp_current_active.values)} RTS epochs for active mcp"
        f" current."
    )

    return flags


def add_quality_flags_to_science_datasets(
    quality_flags: np.ndarray | None,
    rts_epochs: np.ndarray | None,
    datasets: list[xr.Dataset],
) -> None:
    """
    Add quality flags to science datasets.

    Each science epoch's flag is the bitwise OR of the flags of all
    records that fall within that epoch's collection period.

    Parameters
    ----------
    quality_flags : numpy.ndarray or None
        Quality flags (uint8), for each COD_RTS record. If None,
        every science epoch is assigned the MISSING_HK flag.
    rts_epochs : numpy.ndarray
        COD_RTS epochs (TT-J2000 ns), one per COD_RTS record.
    datasets : list[xarray.Dataset]
        Science datasets to update in place with a ``quality_flags`` variable.
    """
    cdf_attrs = ImapCdfAttributes()
    cdf_attrs.add_instrument_variable_attrs("codice", "l1a")
    for dataset in datasets:
        if quality_flags is None or rts_epochs is None:
            sci_quality_flags: np.ndarray = np.full(
                len(dataset.epoch), ImapCodiceL1aFlags.MISSING_HK, dtype=np.uint8
            )
        else:
            # Housekeeping and rts products don't get quality flags.
            if (
                "hskp" in dataset.attrs["Logical_source"]
                or "rts" in dataset.attrs["Logical_source"]
            ):
                continue
            # rts data is sent at 1 Hz and science epochs are ~4 minutes (240 s) apart.
            # A science epoch is flagged if *any* hk record in its collection
            # period is flagged. Science epochs are the center of the
            # collection period, so subtract epoch_delta_minus to get the start of the
            # collection period.
            epoch_starts = dataset.epoch.values - dataset.epoch_delta_minus.values
            epoch_ends = dataset.epoch.values + dataset.epoch_delta_plus.values
            # Close the last collection period at epoch + epoch_delta_plus.
            # rts records past this boundary don't map to any science epoch.
            epoch_edges = np.append(
                epoch_starts,
                dataset.epoch.values[-1] + dataset.epoch_delta_plus.values[-1],
            )
            # Index of the science epoch that each rts record falls under.
            rts_to_sci_inds = (
                np.asarray(np.searchsorted(epoch_edges, rts_epochs, side="right")) - 1
            )
            # Drop rts records that fall outside every collection period.
            valid = (rts_to_sci_inds >= 0) & (rts_to_sci_inds < len(epoch_edges) - 1)
            # Each science flag is the bitwise OR of the flags of its rts records.
            # Example with science epochs at 240, 480, and 720 s and deltas of
            # 120 s (periods 120-360, 360-600, 600-840 s):
            #   rts epochs:       100, 130, 359, 400, 700, 850
            #   rts flags:          1,   0,   0,   1,   0,   1
            #   rts_to_sci_inds:   -1,   0,   0,   1,   2,   3  (-1 and 3 dropped)
            #   Science flags:   [0, 1, 0]
            sci_quality_flags = np.full(
                len(dataset.epoch), ImapCodiceL1aFlags.NONE, dtype=np.uint8
            )
            np.bitwise_or.at(
                sci_quality_flags, rts_to_sci_inds[valid], quality_flags[valid]
            )

            # Flag any epochs that have no rts records in their collection
            # period as MISSING_HK.
            no_hk = (epoch_ends < rts_epochs[0]) | (epoch_starts > rts_epochs[-1])
            sci_quality_flags[no_hk] |= ImapCodiceL1aFlags.MISSING_HK.value

        dataset["quality_flags"] = xr.DataArray(
            data=sci_quality_flags,
            name="quality_flags",
            dims="epoch",
            attrs=cdf_attrs.get_variable_attributes("quality_flags"),
        )
