#!/usr/bin/env python3
"""
Run the processing for a specific instrument & data level.

This module serves as a command line utility to invoke the processing for
a user-supplied instrument and data level.

Examples
--------
    imap_cli --instrument <instrument> --level <data_level>
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from abc import ABC, abstractmethod
from collections.abc import Sequence
from datetime import datetime, timedelta
from pathlib import Path
from time import sleep
from typing import final

import imap_data_access
import numpy as np
import spiceypy
import xarray as xr
from cdflib.xarray import xarray_to_cdf
from cdflib.xarray.xarray_to_cdf import ISTPError
from imap_data_access.file_validation import Version
from imap_data_access.io import IMAPDataAccessError, download
from imap_data_access.processing_input import (
    ProcessingInputCollection,
    ProcessingInputType,
    RepointInput,
    SPICESource,
    SpinInput,
)

import imap_processing
from imap_processing.ancillary.ancillary_dataset_combiner import (
    GlowsAncillaryCombiner,
    MagAncillaryCombiner,
)
from imap_processing.cdf.utils import load_cdf, write_cdf

# TODO: change how we import things and also folder
# structure may?
# From this:
#   from imap_processing.cdf.utils import write_cdf
# To this:
#   from imap_processing import cdf
# In code:
#   call cdf.utils.write_cdf
from imap_processing.codice import codice_l1a, codice_l1b, codice_l2
from imap_processing.ena_maps.utils.naming import MapDescriptor
from imap_processing.glows.l1a.glows_l1a import glows_l1a
from imap_processing.glows.l1b.glows_l1b import glows_l1b, glows_l1b_de
from imap_processing.glows.l2.glows_l2 import glows_l2
from imap_processing.hi import hi_goodtimes, hi_l1a, hi_l1b, hi_l1c, hi_l2
from imap_processing.hit.l1a.hit_l1a import hit_l1a
from imap_processing.hit.l1b.hit_l1b import hit_l1b
from imap_processing.hit.l2.hit_l2 import hit_l2
from imap_processing.idex.idex_l1a import idex_l1a
from imap_processing.idex.idex_l1b import idex_l1b
from imap_processing.idex.idex_l2a import idex_l2a
from imap_processing.idex.idex_l2b import idex_l2b
from imap_processing.lo import lo_pivot_kernel
from imap_processing.lo.constants import LoConstants
from imap_processing.lo.l1a import lo_l1a
from imap_processing.lo.l1b import lo_l1b
from imap_processing.lo.l1c import lo_l1c
from imap_processing.lo.l2 import lo_l2
from imap_processing.mag.constants import DataMode
from imap_processing.mag.l1a.mag_l1a import mag_l1a
from imap_processing.mag.l1b.mag_l1b import mag_l1b
from imap_processing.mag.l1c.mag_l1c import mag_l1c
from imap_processing.mag.l1d.mag_l1d import mag_l1d
from imap_processing.mag.l2.mag_l2 import mag_l2
from imap_processing.spacecraft import quaternions
from imap_processing.spice import pointing_frame, repoint, spin
from imap_processing.swapi.l1.swapi_l1 import swapi_l1
from imap_processing.swapi.l2.swapi_l2 import swapi_l2
from imap_processing.swapi.swapi_utils import read_swapi_lut_table
from imap_processing.swe.l1a.swe_l1a import swe_l1a
from imap_processing.swe.l1b.swe_l1b import swe_l1b
from imap_processing.swe.l2.swe_l2 import swe_l2
from imap_processing.ultra.l1a import ultra_l1a
from imap_processing.ultra.l1b import ultra_l1b
from imap_processing.ultra.l1c import ultra_l1c
from imap_processing.ultra.l2 import ultra_l2
from imap_processing.utils import (
    check_epochs_within_day_offsets,
    filter_day_boundary_data,
    retrieve_mag_l1_inputs_from_l2_offsets,
)

logger = logging.getLogger(__name__)

RETRY_EXIT_CODE = 75  # Exit code indicating the job should be retried
# (e.g., imap-data-access 503 SlowDown).


def _parse_args() -> argparse.Namespace:
    """
    Parse the command line arguments.

    The expected input format is:
    --instrument "mag"
    --data-level "l1a"
    --descriptor "all"
    --start-date "20231212"
    --dependency '{
            "dependency": [
                {
                    "type": "ancillary",
                    "files": [
                        "imap_mag_l1b-cal_20250101_v001.cdf",
                        "imap_mag_l1b-cal_20250103_20250104_v002.cdf"
                    ]
                },
                {
                    "type": "science",
                    "files": [
                        "imap_idex_l2_sci_20240312_v001.0000.cdf",
                        "imap_idex_l2_sci_20240312_v001.0001.cdf"
                    ]
                }
            ],
            "version": {
                "sci": {"major_version": 2, "minor_version": 1}
            }
        }'
    --upload-to-sdc

    Returns
    -------
    args : argparse.Namespace
        An object containing the parsed arguments and their values.
    """
    description = (
        "This command line program invokes the processing pipeline "
        "for a specific instrument and data level. Example usage: "
        '"imap_cli --instrument "mag" '
        '--data-level "l1a" '
        '--descriptor "all" '
        ' --start-date "20231212" '
        '--repointing "repoint12345" '
        '--dependency "{'
        '    "dependency": ['
        "        {"
        '            "type": "ancillary",'
        '            "files": ['
        '                "imap_mag_l1b-cal_20250101_v001.cdf",'
        '                "imap_mag_l1b-cal_20250103_20250104_v002.cdf"'
        "            ]"
        "        },"
        "        {"
        '            "type": "science",'
        '            "files": ['
        '                "imap_idex_l2_sci_20240312_v001.0000.cdf",'
        '                "imap_idex_l2_sci_20240312_v001.0001.cdf"'
        "            ]"
        "        }"
        "    ],"
        '    "version": {'
        '        "sci": {"major_version": 2, "minor_version": 1}'
        "    }"
        "}"
        ' --upload-to-sdc"'
    )
    instrument_help = (
        "The instrument to process. Acceptable values are: "
        f"{imap_data_access.VALID_INSTRUMENTS}"
    )
    level_help = (
        "The data level to process. Acceptable values are: "
        f"{imap_processing.PROCESSING_LEVELS}"
    )
    descriptor_help = (
        "The descriptor of the product to process. This could be 'all' or a specific "
        "descriptor like 'sci-1min'. Default is 'all'."
    )
    dependency_help = (
        "Dependency information in str format. This is an object that wraps the"
        " dependency list together with the per-descriptor output versions."
        "Example:"
        "'{"
        '    "dependency": ['
        "        {"
        '            "type": "ancillary",'
        '            "files": ['
        '                "imap_mag_l1b-cal_20250101_v001.cdf",'
        '                "imap_mag_l1b-cal_20250103_20250104_v002.cdf"'
        "            ]"
        "        },"
        "        {"
        '            "type": "science",'
        '            "files": ['
        '                "imap_idex_l2_sci_20240312_v000.cdf",'
        '                "imap_idex_l2_sci_20240312_v001.cdf"'
        "            ]"
        "        }"
        "    ],"
        '    "version": {"sci": '
        '{"major_version": 2, "minor_version": 1}}'
        "}'"
        "    A path to a JSON file containing this same information may also be"
        " passed in. If dependency is a string ending in '.json', it will be"
        " interpreted as such a file path: an existing local file is used as-is,"
        " otherwise the file is downloaded from the IMAP SDC."
    )

    parser = argparse.ArgumentParser(prog="imap_cli", description=description)
    # TODO: Add version here and change our current "version" to "data-version"?
    # parser.add_argument(
    #     "--version",
    #     action="version",
    #     version=f"%(prog)s {imap_processing.__version__}",
    # )
    # Logging level
    parser.add_argument(
        "--debug",
        help="Print lots of debugging statements",
        action="store_const",
        dest="loglevel",
        const=logging.DEBUG,
        default=logging.INFO,
    )
    parser.add_argument("--instrument", type=str, required=True, help=instrument_help)
    parser.add_argument("--data-level", type=str, required=True, help=level_help)
    # TODO: unused for now, but needed for batch job handling
    # pass through of status in AWS
    parser.add_argument(
        "--descriptor", type=str, required=False, help=descriptor_help, default="all"
    )

    parser.add_argument(
        "--start-date",
        type=str,
        required=False,
        help="Start time for the output data. Format: YYYYMMDD",
    )

    parser.add_argument(
        "--end-date",
        type=str,
        required=False,
        help="DEPRECATED: Do not use this."
        "End time for the output data. If not provided, start_time will be used "
        "for end_time. Format: YYYYMMDD",
    )
    parser.add_argument(
        "--repointing",
        type=str,
        required=False,
        help="Repointing time for output data. Replaces start_time if both are "
        "provided. Format: repoint#####",
    )

    # TODO - Remove support for this eventually
    parser.add_argument(
        "--version",
        type=str,
        required=False,
        default=None,
        help="Version of the data. Format: vXXX",
    )
    parser.add_argument(
        "--dependency",
        type=str,
        required=True,
        help=dependency_help,
    )

    parser.add_argument(
        "--upload-to-sdc",
        action="store_true",
        required=False,
        help="Upload completed output files to the IMAP SDC.",
    )
    args = parser.parse_args()

    # Set the basic logging configuration for all users
    # of the CLI tool.
    logging.basicConfig(
        format="%(asctime)s - %(levelname)s:%(name)s:%(message)s",
        level=args.loglevel,
        datefmt="%Y-%m-%d %H:%M:%S",
    )

    # If the dependency argument was passed in as a json file, read it into a string
    if args.dependency.endswith(".json"):
        logger.info(
            f"Interpreting dependency argument as a JSON file: {args.dependency}"
        )
        if not Path(args.dependency).exists():
            dependency_filepath = download(args.dependency)
        else:
            dependency_filepath = args.dependency
        with open(dependency_filepath) as f:
            args.dependency = f.read()

    return args


def _validate_args(args: argparse.Namespace) -> None:
    """
    Ensure that the  arguments are valid before kicking off the processing.

    Parameters
    ----------
    args : argparse.Namespace
        An object containing the parsed arguments and their values.
    """
    if args.instrument not in imap_data_access.VALID_INSTRUMENTS:
        raise ValueError(
            f"{args.instrument} is not in the supported instrument list: "
            f"{imap_data_access.VALID_INSTRUMENTS}"
        )
    if args.data_level not in imap_processing.PROCESSING_LEVELS[args.instrument]:
        raise ValueError(
            f"{args.data_level} is not a supported data level for the {args.instrument}"
            " instrument, valid levels are: "
            f"{imap_processing.PROCESSING_LEVELS[args.instrument]}"
        )
    if args.start_date is None and args.repointing is None:
        raise ValueError(
            "Either start_date or repointing must be provided. "
            "Run 'imap_cli -h' for more information."
        )

    if (
        args.start_date is not None
        and not imap_data_access.ScienceFilePath.is_valid_date(args.start_date)
    ):
        raise ValueError(f"{args.start_date} is not a valid date, use format YYYYMMDD.")

    if (
        args.repointing is not None
        and not imap_data_access.ScienceFilePath.is_valid_repointing(args.repointing)
    ):
        raise ValueError(
            f"{args.repointing} is not a valid repointing, use format repoint#####."
        )

    if getattr(args, "end_date", None) is not None:
        logger.warning(
            "The end_date argument is deprecated and will be ignored. Do not use."
        )


class ProcessInstrument(ABC):
    """
    An abstract base class containing a method to process an instrument.

    Parameters
    ----------
    data_level : str
        The data level to process (e.g. ``l1a``).
    data_descriptor : str
        The descriptor of the data to process (e.g. ``sci``).
    dependency_str : str
        A string representation of an object that wraps the dependency list
        produced by ProcessingInputCollection.serialize() together with the
        per-descriptor output versions produced by the job:
        '{
            "dependency": [
                {
                    "type": "ancillary",
                    "files": [
                        "imap_mag_l1b-cal_20250101_v001.cdf",
                        "imap_mag_l1b-cal_20250103_20250104_v002.cdf"
                    ]
                },
                {
                    "type": "ancillary",
                    "files": [
                        "imap_mag_l1b-lut_20250101_v001.cdf",
                    ]
                },
                {
                    "type": "science",
                    "files": [
                        "imap_mag_l1a_norm-magi_20240312_v000.cdf",
                        "imap_mag_l1a_norm-magi_20240312_v001.cdf"
                    ]
                },
                {
                    "type": "science",
                    "files": [
                        "imap_idex_l2_sci_20240312_v000.cdf",
                        "imap_idex_l2_sci_20240312_v001.cdf"
                    ]
                }
            ],
            "version": {
                "sci": {"major_version": 2, "minor_version": 1},
                ...
            }
        }'
        The version block determines the version of each produced product
        (matched by descriptor).
    start_date : str
        The start date for the output data in YYYYMMDD format.
    repointing : str
        The repointing for the output data in the format 'repoint#####'.
    version : str
        Fallback version string.
    upload_to_sdc : bool
        A flag indicating whether to upload the output file to the SDC.
    """

    class ImapFileExistsError(Exception):
        """Indicates a failure because the files already exist."""

        pass

    def __init__(
        self,
        data_level: str,
        data_descriptor: str,
        dependency_str: str,
        start_date: str,
        repointing: str | None,
        version: str,  # TODO - remove this argument eventually
        upload_to_sdc: bool,
    ) -> None:
        self.data_level = data_level
        self.descriptor = data_descriptor

        self.start_date = start_date
        self.repointing = repointing
        self.upload_to_sdc = upload_to_sdc

        # The dependency argument is an object of the form
        # {"dependency": [...], "version": {<descriptor>: {...}}}. The
        # per-descriptor product versions are extracted here and the dependency
        # list is preserved as `self.dependency_str` so that
        # ProcessingInputCollection.deserialize continues to work unchanged.
        parsed_dependency = json.loads(dependency_str) if dependency_str else {}
        # Tolerate the old format where the dependency argument is a bare list
        # of dependency objects (no wrapping object and no version block).
        if isinstance(parsed_dependency, list):
            logger.warning("Old dependency format detected, converting to new format.")
            parsed_dependency = {"dependency": parsed_dependency}
        version_block = parsed_dependency.get("version", {})
        self.dependency_str = json.dumps(parsed_dependency.get("dependency", []))
        self._fallback_version = version

        # Map each produced descriptor to a Version built from major/minor
        self.version_map: dict[str, Version] = {
            descriptor: Version(info["major_version"], info["minor_version"])
            for descriptor, info in version_block.items()
        }

    def _resolve_version(self, descriptor: str) -> Version:
        """
        Return the Version to use for a product with the given descriptor.

        Parameters
        ----------
        descriptor : str
            The product descriptor (the final field of ``Logical_source``).

        Returns
        -------
        Version
            The Version to use for the product.
        """
        if descriptor not in self.version_map:
            msg = f"No version provided for descriptor: '{descriptor}'"
            logger.warning(msg)
        return self.version_map.get(descriptor, self._fallback_version)

    def _resolve_kernel_minor_version(self, descriptor: str) -> int:
        """
        Return the minor version to use in the filename of a generated kernel.

        Parameters
        ----------
        descriptor : str
            The descriptor of the kernel job, e.g. "pointing-attitude".

        Returns
        -------
        int
            The minor version for the kernel filename.
        """
        resolved_version = self._resolve_version(descriptor)
        if resolved_version is None:
            raise ValueError(
                f"No version provided for {descriptor} processing. "
                f"Provide a version for the '{descriptor}' descriptor in "
                "the dependency JSON's version block, or a fallback --version."
            )
        return (
            resolved_version.minor
            if isinstance(resolved_version, Version)
            else int(resolved_version.lstrip("v"))
        )

    def upload_products(self, products: list[Path]) -> None:
        """
        Upload data products to the IMAP SDC.

        An upload that S3 throttles with a 503 SlowDown, or whose connection drops,
        is retried, and the process exits with the retry exit code if it keeps
        failing.

        Parameters
        ----------
        products : list[Path]
            A list of file paths to upload to the SDC.
        """
        if self.upload_to_sdc:
            if not products:
                logger.info("No files to upload.")
                return

            for filename in products:
                max_retries = 3

                for attempt in range(max_retries):
                    try:
                        logger.info(f"Uploading file: {filename}")
                        imap_data_access.upload(filename)
                        break

                    except IMAPDataAccessError as e:
                        message = str(e)
                        throttled = "503" in message and "SlowDown" in message
                        # The file may have been stored before the connection
                        # dropped, in which case the retry skips it as existing
                        connection_dropped = "Connection aborted" in message

                        if "FileAlreadyExists" in message and "409" in message:
                            logger.warning(
                                "Skipping upload of existing file, %s", filename
                            )
                            break
                        elif throttled or connection_dropped:
                            if attempt < max_retries - 1:
                                logger.warning(
                                    "Upload failed: %s. Waiting 5 seconds before "
                                    "retrying...",
                                    message,
                                )
                                sleep(5)
                                continue

                            logger.error(
                                f"Upload failed after {max_retries} attempts. Exiting "
                                f"with code {RETRY_EXIT_CODE}."
                            )
                            sys.exit(RETRY_EXIT_CODE)

                        logger.error(f"Upload failed with error: {message}")
                        raise

                    except Exception as e:
                        logger.error(f"Upload failed unknown error: {e}")
                        raise

    @final
    def process(self) -> None:
        """
        Run the processing workflow and cannot be overridden by subclasses.

        Each IMAP processing step consists of three steps:
        1. Pre-processing actions such as downloading dependencies for processing.
        2. Do the data processing. The result of this step will usually be a list
        of new products (files).
        3. Post-processing actions such as uploading files to the IMAP SDC.
        4. Final cleanup actions.
        """
        imap_processing_version = imap_processing.__version__
        logger.info(f"IMAP Processing Version: {imap_processing_version}")
        logger.info(f"Processing {self.__class__.__name__} level {self.data_level}")
        logger.info("Beginning preprocessing (download dependencies)")
        dependencies = self.pre_processing()
        logger.info("Beginning actual processing")
        products = self.do_processing(dependencies)
        logger.info("Beginning postprocessing (uploading data products)")
        self.post_processing(products, dependencies)
        self.cleanup()
        logger.info("Processing complete")
        # Log version again for truncated or unusually large logs
        logger.info(f"IMAP Processing Version: {imap_processing_version}")

    def pre_processing(self) -> ProcessingInputCollection:
        """
        Complete pre-processing.

        For this baseclass, pre-processing consists of downloading dependencies
        for processing and furnishing any spice kernels in the input
        dependencies. Child classes can override this method to customize the
        pre-processing actions.

        Returns
        -------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.
        """
        dependencies = ProcessingInputCollection()
        dependencies.deserialize(self.dependency_str)
        dependencies.download_all_files()

        # Furnish spice kernels
        kernel_paths = dependencies.get_file_paths(data_type=SPICESource.SPICE.value)
        logger.info(f"Furnishing kernels: {[k.name for k in kernel_paths]}")
        spiceypy.furnsh([str(kernel_path.resolve()) for kernel_path in kernel_paths])

        # Set spin table paths in mutable module attributes
        spin.set_global_spin_table_paths(
            dependencies.get_file_paths(data_type=SpinInput.data_type)
        )

        # Set repoint table path in mutable module attribute
        repoint.set_global_repoint_table_paths(
            dependencies.get_file_paths(data_type=RepointInput.data_type)
        )

        return dependencies

    @abstractmethod
    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> Sequence[xr.Dataset | Path]:
        """
        Abstract method that processes the IMAP processing steps.

        All child classes must implement this method. Input is
        object containing dependencies and output is
        list of xr.Dataset containing processed data(s).

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        Sequence[xr.Dataset | Path]
            Sequence of products and paths produced.
        """
        raise NotImplementedError

    def post_processing(
        self,
        processed_data: Sequence[xr.Dataset | Path],
        dependencies: ProcessingInputCollection,
    ) -> list[Path]:
        """
        Complete post-processing.

        Default post-processing consists of the following:
        For each xarray.Dataset:
            1. Set `Data_version` global attribute.
            2. Set `Repointing` global attribute for appropriate products.
            3. Set `Start_date` global attribute.
            4. Set `Parents` global attribute.
            5. Write the xarray.Dataset to a local CDF file.
        The resulting paths to CDF files as well as any Path included in the
        `processed_data` input are then uploaded to the IMAP SDC.

        Child classes can override this method to customize the
        post-processing actions.

        The values from start_date and/or repointing are used to generate the output
        file name if supplied. All other filename fields are derived from the
        dataset attributes.

        Parameters
        ----------
        processed_data : Sequence[xarray.Dataset | Path]
            A sequence of datasets (products) and paths produced by the do_processing
            method.
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        list[Path]
            List of paths to CDF files produced.
        """
        products: list[Path] = []

        if len(processed_data) == 0:
            logger.info("No products to write to CDF file.")
            return products

        logger.info("Writing products to local storage")

        # Parent files used to create these datasets
        # https://spdf.gsfc.nasa.gov/istp_guide/gattributes.html.
        parent_files = [p.name for p in dependencies.get_file_paths()]
        logger.info("Parent files: %s", parent_files)

        # Start date is either the start date or the repointing.
        # if it is the repointing, default to using the first epoch in the file as
        # start_date.
        # If it is start_date, skip repointing in the output filename.

        for ds in processed_data:
            if isinstance(ds, xr.Dataset):
                # Look up the version for this product by its descriptor (the
                # final field of Logical_source).
                descriptor = ds.attrs.get("Logical_source", "").split("_")[-1]
                if descriptor == "":
                    logger.error("No descriptor found in dataset.")
                version = self._resolve_version(descriptor)
                logger.info(f"Product {descriptor} version: {version}")
                # `Data_version` is stored without the leading `v`.
                ds.attrs["Data_version"] = str(version).lstrip("v")
                if self.repointing is not None:
                    ds.attrs["Repointing"] = self.repointing
                ds.attrs["Start_date"] = self.start_date
                # Don't overwrite Parents if processing already set it (e.g.
                # MAG L2 records the L1 file actually used, not the passed-in
                # dependency).
                if "Parents" not in ds.attrs:
                    ds.attrs["Parents"] = parent_files
                products.append(write_cdf(ds))
            else:
                # A path to a product that was already written out
                products.append(ds)

        self.upload_products(products)
        return products

    @final
    def cleanup(self) -> None:
        """Cleanup from processing."""
        logger.info("Clearing furnished SPICE kernels")
        spiceypy.kclear()


class Codice(ProcessInstrument):
    """Process CoDICE."""

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform CoDICE specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
         dataset : xr.Dataset
            Xr.Dataset of cdf file paths.
        """
        print(f"Processing CoDICE {self.data_level}")
        datasets: list[xr.Dataset] = []

        if self.data_level == "l1a":
            # process data
            datasets = codice_l1a.process_l1a(dependencies)
            print(datasets)
            for i, ds in enumerate(datasets):
                print(ds.attrs["Logical_source"])
                datasets[i] = filter_day_boundary_data(ds, self.start_date)

        elif self.data_level == "l1b":
            science_files = dependencies.get_file_paths(source="codice")
            if len(science_files) != 1:
                raise ValueError(
                    f"CoDICE L1B requires exactly one input science file, received: "
                    f"{science_files}."
                )
            # process data
            datasets = [codice_l1b.process_codice_l1b(science_files[0])]

        elif self.data_level == "l2":
            datasets = [codice_l2.process_codice_l2(self.descriptor, dependencies)]

        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


class Glows(ProcessInstrument):
    """Process GLOWS."""

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform GLOWS specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        datasets : xr.Dataset
            Xr.dataset of products.
        """
        print(f"Processing GLOWS {self.data_level}")
        datasets: list[xr.Dataset] = []

        if self.data_level == "l1a":
            science_files = dependencies.get_file_paths(source="glows", data_type="l0")
            if len(science_files) != 1:
                raise ValueError(
                    f"GLOWS L1A requires exactly one input science file, received: "
                    f"{science_files}."
                )
            datasets = glows_l1a(science_files[0])

        elif self.data_level == "l1b":
            science_files = dependencies.get_file_paths(source="glows", data_type="l1a")
            if len(science_files) != 1:
                raise ValueError(
                    f"GLOWS L1B requires exactly one input science file, received: "
                    f"{science_files}."
                )
            input_dataset = load_cdf(science_files[0])

            # Load conversion table (needed for both hist and DE)
            conversion_table_file = dependencies.get_processing_inputs(
                descriptor="l1b-conversion-table-for-anc-data"
            )[0]

            with open(conversion_table_file.imap_file_paths[0].construct_path()) as f:
                conversion_table_dict = json.load(f)

            # Use end date buffer for ancillary data
            current_day = np.datetime64(
                f"{self.start_date[:4]}-{self.start_date[4:6]}-{self.start_date[6:]}"
            )
            day_buffer = current_day + np.timedelta64(3, "D")

            if "hist" in self.descriptor:
                # Create file lists for each ancillary type
                excluded_regions_files = dependencies.get_processing_inputs(
                    descriptor="l1b-map-of-excluded-regions"
                )[0]
                uv_sources_files = dependencies.get_processing_inputs(
                    descriptor="l1b-map-of-uv-sources"
                )[0]
                suspected_transients_files = dependencies.get_processing_inputs(
                    descriptor="l1b-suspected-transients"
                )[0]
                exclusions_by_instr_team_files = dependencies.get_processing_inputs(
                    descriptor="l1b-exclusions-by-instr-team"
                )[0]
                pipeline_settings = dependencies.get_processing_inputs(
                    descriptor="pipeline-settings"
                )[0]

                # Create combiners for each ancillary dataset
                excluded_regions_combiner = GlowsAncillaryCombiner(
                    excluded_regions_files, day_buffer
                )
                uv_sources_combiner = GlowsAncillaryCombiner(
                    uv_sources_files, day_buffer
                )
                # The spin-id-keyed mask lists can be cumulative files covering
                # the whole mission. Build them only for the days this L1A file
                # can touch (+-1 day for blocks crossing midnight) instead of
                # copying every 3600-character mask to each day of the range.
                mask_list_window = (
                    current_day - np.timedelta64(1, "D"),
                    current_day + np.timedelta64(1, "D"),
                )
                suspected_transients_combiner = GlowsAncillaryCombiner(
                    suspected_transients_files,
                    day_buffer,
                    date_window=mask_list_window,
                )
                exclusions_by_instr_team_combiner = GlowsAncillaryCombiner(
                    exclusions_by_instr_team_files,
                    day_buffer,
                    date_window=mask_list_window,
                )
                pipeline_settings_combiner = GlowsAncillaryCombiner(
                    pipeline_settings, day_buffer
                )

                datasets = [
                    glows_l1b(
                        input_dataset,
                        excluded_regions_combiner.combined_dataset,
                        uv_sources_combiner.combined_dataset,
                        suspected_transients_combiner.combined_dataset,
                        exclusions_by_instr_team_combiner.combined_dataset,
                        pipeline_settings_combiner.combined_dataset,
                        conversion_table_dict,
                    )
                ]
            else:
                # Direct events
                datasets = [glows_l1b_de(input_dataset, conversion_table_dict)]

        elif self.data_level == "l2":
            science_files = dependencies.get_file_paths(source="glows", data_type="l1b")
            if len(science_files) != 1:
                raise ValueError(
                    f"GLOWS L2 requires exactly one input science file, "
                    f"received: {science_files}."
                )
            input_dataset = load_cdf(science_files[0])

            # Load pipeline settings for L2 processing
            current_day = np.datetime64(
                f"{self.start_date[:4]}-{self.start_date[4:6]}-{self.start_date[6:]}"
            )
            day_buffer = current_day + np.timedelta64(3, "D")
            pipeline_settings_input = dependencies.get_processing_inputs(
                descriptor="pipeline-settings"
            )[0]
            pipeline_settings_combiner = GlowsAncillaryCombiner(
                pipeline_settings_input, day_buffer
            )
            calibration_input = dependencies.get_processing_inputs(
                descriptor="l2-calibration"
            )[0]
            calibration_combiner = GlowsAncillaryCombiner(calibration_input, day_buffer)

            datasets = glows_l2(
                input_dataset,
                pipeline_settings_combiner.combined_dataset,
                calibration_combiner.combined_dataset,
            )

        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


class Hi(ProcessInstrument):
    """Process IMAP-Hi."""

    def do_processing(  # noqa: PLR0912
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform IMAP-Hi specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        datasets : xr.Dataset
            Xr.Dataset of products.
        """
        print(f"Processing IMAP-Hi {self.data_level}")
        datasets: list[xr.Dataset] = []

        if self.data_level == "l1a":
            science_files = dependencies.get_file_paths(source="hi")
            if len(science_files) != 1:
                raise ValueError(
                    f"Unexpected science_files found for Hi L1A:"
                    f"{science_files}. Expected only one dependency."
                )
            datasets = hi_l1a.hi_l1a(science_files[0])
        elif self.data_level == "l1b":
            l0_files = dependencies.get_file_paths(source="hi", descriptor="raw")
            if l0_files:
                datasets = hi_l1b.housekeeping(l0_files[0])
            elif "goodtimes" in self.descriptor:
                # Check self.repointing is not None (for mypy type checking)
                if self.repointing is None:
                    raise ValueError(
                        "Repointing must be provided for Hi Goodtimes processing."
                    )

                # Goodtimes processing
                l1b_de_paths = dependencies.get_file_paths(
                    source="hi", data_type="l1b", descriptor="de"
                )
                if not l1b_de_paths:
                    raise ValueError("No L1B DE files found for goodtimes processing")

                l1b_hk_paths = dependencies.get_file_paths(
                    source="hi", data_type="l1b", descriptor="hk"
                )
                if len(l1b_hk_paths) != 1:
                    raise ValueError(
                        f"Expected one L1B HK file, got {len(l1b_hk_paths)}"
                    )

                cal_prod_paths = dependencies.get_file_paths(
                    data_type="ancillary", descriptor="cal-prod"
                )
                if len(cal_prod_paths) != 1:
                    raise ValueError(
                        f"Expected one cal-prod ancillary file, "
                        f"got {len(cal_prod_paths)}"
                    )

                l1a_diagfee_paths = dependencies.get_file_paths(
                    source="hi", data_type="l1a", descriptor="diagfee"
                )
                if len(l1a_diagfee_paths) != 1:
                    raise ValueError(
                        f"Expected one L1A DIAG_FEE file, got {len(l1a_diagfee_paths)}"
                    )

                # Load CDFs before passing to hi_goodtimes
                l1b_de_datasets = [load_cdf(path) for path in l1b_de_paths]
                l1b_hk = load_cdf(l1b_hk_paths[0])
                l1a_diagfee = load_cdf(l1a_diagfee_paths[0])

                datasets = hi_goodtimes.hi_goodtimes(
                    self.repointing,
                    l1b_de_datasets,
                    l1b_hk,
                    l1a_diagfee,
                    cal_prod_paths[0],
                )
            else:
                l1a_de_file = dependencies.get_file_paths(
                    source="hi", data_type="l1a", descriptor="de"
                )[0]
                l1b_hk_file = dependencies.get_file_paths(
                    source="hi", data_type="l1b", descriptor="hk"
                )[0]
                esa_energies_csv = dependencies.get_file_paths(
                    data_type="ancillary", descriptor="esa-energies"
                )[0]
                datasets = hi_l1b.annotate_direct_events(
                    load_cdf(l1a_de_file),
                    load_cdf(l1b_hk_file),
                    esa_energies_csv,
                )
        elif self.data_level == "l1c":
            if "pset" in self.descriptor:
                # L1C PSET processing
                l1b_de_paths = dependencies.get_file_paths(
                    source="hi", data_type="l1b", descriptor="de"
                )
                if len(l1b_de_paths) != 1:
                    raise ValueError(
                        f"Expected exactly one DE science dependency. "
                        f"Got {l1b_de_paths}"
                    )

                # Get ancillary dependencies
                anc_dependencies = dependencies.get_processing_inputs(
                    data_type="ancillary"
                )
                if len(anc_dependencies) != 2:
                    raise ValueError(
                        f"Expected two ancillary dependencies (cal-prod and "
                        f"backgrounds). Got "
                        f"{[anc_dep.descriptor for anc_dep in anc_dependencies]}"
                    )

                # Create mapping from descriptor to path
                anc_path_dict = {
                    dep.descriptor.split("-", 1)[1]: dep.imap_file_paths[
                        0
                    ].construct_path()
                    for dep in anc_dependencies
                }

                # Verify we have all required ancillary files
                if (
                    "cal-prod" not in anc_path_dict
                    or "backgrounds" not in anc_path_dict
                ):
                    raise ValueError(
                        f"Missing required ancillary files. Expected 'cal-prod' "
                        f"and 'backgrounds', got "
                        f"{list(anc_path_dict.keys())}"
                    )

                # Load goodtimes dependency
                goodtimes_paths = dependencies.get_file_paths(
                    source="hi", data_type="l1b", descriptor="goodtimes"
                )
                if len(goodtimes_paths) != 1:
                    raise ValueError(
                        f"Expected exactly one goodtimes dependency. "
                        f"Got {goodtimes_paths}"
                    )

                datasets = hi_l1c.hi_l1c(
                    load_cdf(l1b_de_paths[0]),
                    anc_path_dict["cal-prod"],
                    load_cdf(goodtimes_paths[0]),
                    anc_path_dict["backgrounds"],
                )
        elif self.data_level == "l2":
            science_paths = dependencies.get_file_paths(source="hi", data_type="l1c")
            anc_dependencies = dependencies.get_processing_inputs(data_type="ancillary")
            if len(anc_dependencies) != 3:
                raise ValueError(
                    f"Expected three ancillary dependencies for L2 processing including"
                    f"cal-prod, esa-energies, and esa-eta-fit-factors."
                    f"Got {[anc_dep.descriptor for anc_dep in anc_dependencies]}"
                    "."
                )
            # Get individual L2 ancillary dependencies
            # Strip the "45sensor" or "90sensor" off the ancillary descriptor and
            # create a mapping from descriptor to path
            l2_ancillary_path_dict = {
                "-".join(dep.descriptor.split("-")[1:]): dep.imap_file_paths[
                    0
                ].construct_path()
                for dep in anc_dependencies
            }
            datasets = hi_l2.hi_l2(
                science_paths,
                l2_ancillary_path_dict,
                self.descriptor,
            )
        else:
            raise NotImplementedError(
                f"Hi processing not implemented for level {self.data_level}"
            )
        return datasets


class Hit(ProcessInstrument):
    """Process HIT."""

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform HIT specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        datasets : xr.Dataset
            Xr.Dataset of datasets.
        """
        print(f"Processing HIT {self.data_level}")
        datasets: list[xr.Dataset] = []

        dependency_list = dependencies.processing_input
        if self.data_level == "l1a":
            # Two inputs - L0 and SPICE
            if len(dependency_list) > 2:
                raise ValueError(
                    f"Unexpected dependencies found for HIT L1A:"
                    f"{dependency_list}. Expected only 2 dependencies, "
                    f"L0 and time kernels."
                )
            # process data to L1A products
            science_files = dependencies.get_file_paths(source="hit", descriptor="raw")
            datasets = hit_l1a(science_files[0], self.start_date)

        elif self.data_level == "l1b":
            l0_files = dependencies.get_file_paths(source="hit", descriptor="raw")
            l1a_files = dependencies.get_file_paths(source="hit", data_type="l1a")
            if len(l0_files) == 1:
                # Path to CCSDS file to process housekeeping
                dependency = l0_files[0]
            else:
                # 1 science file
                if len(l1a_files) > 1:
                    raise ValueError(
                        f"Unexpected dependencies found for HIT L1B:"
                        f"{l1a_files}. Expected only one dependency."
                    )
                # Add L1A dataset to process science data
                dependency = load_cdf(l1a_files[0])
            # process data to L1B products
            datasets = [hit_l1b(dependency, self.descriptor)]

        elif self.data_level == "l2":
            # 1 science files and 4 ancillary files
            if len(dependency_list) != 5:
                raise ValueError(
                    f"Unexpected dependencies found for HIT L2:"
                    f"{dependency_list}. Expected only five dependencies."
                )
            # Add L1B dataset to process science data
            science_files = dependencies.get_file_paths(
                source="hit", descriptor="-rates"
            )
            ancillary_files = dependencies.get_file_paths(
                source="hit", descriptor="-dt"
            )
            if len(science_files) > 1:
                raise ValueError(
                    "Multiple science files processing is not supported for HIT L2."
                )
            if len(ancillary_files) != 4:
                raise ValueError(
                    "Unexpected ancillary files found for HIT L2:"
                    f"{ancillary_files}. Expected 4 ancillary files."
                )
            l1b_dataset = load_cdf(science_files[0])
            # process data to L2 products
            datasets = [hit_l2(l1b_dataset, ancillary_files)]

        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


class Idex(ProcessInstrument):
    """Process IDEX."""

    def do_processing(  # noqa: PLR0912
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform IDEX specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        datasets : xr.Dataset
            Xr.Dataset of cdf file paths.
        """
        print(f"Processing IDEX {self.data_level}")
        datasets: list[xr.Dataset] = []

        dependency_list = dependencies.processing_input
        if self.data_level == "l1a":
            if len(dependency_list) > 2:
                raise ValueError(
                    f"Unexpected dependencies found for IDEX L1A:"
                    f"{dependency_list}. Expected only two dependency."
                )
            # get l0 files
            science_files = dependencies.get_file_paths(source="idex")
            datasets = idex_l1a(science_files, self.start_date)
        elif self.data_level == "l1b":
            n_expected_deps = 3 if self.descriptor == "sci-10days" else 1
            if len(dependency_list) != n_expected_deps:
                raise ValueError(
                    f"Unexpected dependencies found for IDEX L1B {self.descriptor}:"
                    f"{dependency_list}. Expected only {n_expected_deps} dependencies."
                )
            science_files = dependencies.get_file_paths(source="idex")
            if not science_files:
                raise ValueError("No science files found for IDEX L1B processing.")
            # IDEX l1b requires spice kernels and since there may be events that occur
            # before the start date of the job, there is a buffer added to the upstream
            # dependency query. This means that there may be multiple l1a science files
            # that are returned but we only want to process the file with the same
            # start date.
            l1a_file = [f for f in science_files if self.start_date in f.name]
            if not l1a_file:
                raise ValueError(
                    f"No L1A science file found for IDEX L1B processing with start "
                    f"date {self.start_date}. Out of science files: {science_files}"
                )
            l1a_file = l1a_file[0]
            logger.info(f"Processing IDEX l1b using l1a file: {l1a_file.name}")
            # process data
            dataset = idex_l1b(load_cdf(l1a_file), self.descriptor)
            datasets = [dataset] if dataset else []
        elif self.data_level == "l2a":
            if len(dependency_list) != 3:
                raise ValueError(
                    f"Unexpected dependencies found for IDEX L2A:"
                    f"{dependency_list}. Expected three dependencies."
                )
            science_files = dependencies.get_file_paths(source="idex")
            dependency = load_cdf(science_files[0])
            anc_paths = dependencies.get_file_paths(data_type="ancillary")
            ancillary_files = {}
            for path in anc_paths:
                ancillary_files[path.stem.split("_")[2]] = path
            datasets = [idex_l2a(dependency, ancillary_files)]
        elif self.data_level == "l2b":
            if len(dependency_list) < 3 or len(dependency_list) > 4:
                raise ValueError(
                    f"Unexpected dependencies found for IDEX L2B:"
                    f"{dependency_list}. Expected three or four dependencies."
                )
            # L2A and L2B are both processed on the same 10-day cadence, so there
            # should be exactly one L2A science file matching this job's start date.
            sci_files = dependencies.get_file_paths(
                source="idex", descriptor="sci-10days"
            )
            hk_files = dependencies.get_file_paths(
                source="idex", descriptor="msg-10days"
            )
            if not sci_files or not hk_files:
                raise ValueError(
                    "No L2A science file or L1B msg-10day file found for "
                    "IDEX L2B processing"
                )
            l2a_dataset = load_cdf(sci_files[0])
            hk_dataset = load_cdf(hk_files[0])
            datasets = idex_l2b(l2a_dataset, hk_dataset, self.start_date)

        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


class Lo(ProcessInstrument):
    """Process IMAP-Lo."""

    @staticmethod
    def _pointings_at_pivot_angle(
        dependencies: ProcessingInputCollection, map_pivot_angle: int
    ) -> set[int]:
        """
        Find the pointings that were taken at the pivot angle of a map.

        A pointing's pivot angle is recorded in its goodtimes product, which is
        also the product the other inputs of that pointing are selected by.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.
        map_pivot_angle : int
            The pivot angle [degrees] of the map being made.

        Returns
        -------
        set[int]
            The repointings whose pivot angle is that of the map.
        """
        at_pivot_angle = set()
        for goodtimes_path in dependencies.get_file_paths(
            source="lo", descriptor="goodtimes"
        ):
            goodtimes = load_cdf(goodtimes_path)
            repointing = imap_data_access.ScienceFilePath(
                goodtimes_path.name
            ).repointing
            if "pivot" not in goodtimes:
                logger.info(f"Dropping {goodtimes_path.name} - no pivot angle.")
                continue

            pivot_angle = np.atleast_1d(goodtimes["pivot"].values)[0]
            if (
                abs(pivot_angle - map_pivot_angle)
                < LoConstants.PSET_PIVOT_ANGLE_TOLERANCE
            ):
                at_pivot_angle.add(repointing)
            else:
                logger.info(
                    f"Dropping repoint{repointing}, its pivot angle {pivot_angle} "
                    f"is not the {map_pivot_angle} degree pivot angle of the map."
                )

        return at_pivot_angle

    @staticmethod
    def _pointings_in_esa_mode(
        dependencies: ProcessingInputCollection,
        map_esa_mode: int,
        repointings: set[int] | None,
    ) -> set[int]:
        """
        Find the pointings that were flown in the ESA mode of a map.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Dependencies to process.
        map_esa_mode : int
            The ESA mode of the map being made, 0 for HiRes and 1 for HiThr.
        repointings : set[int] | None
            The repointings to consider, or None to consider every one.

        Returns
        -------
        set[int]
            The repointings flown in the map's ESA mode.
        """
        in_esa_mode = set()
        for histrates_path in dependencies.get_file_paths(
            source="lo", descriptor="histrates"
        ):
            repointing = imap_data_access.ScienceFilePath(
                histrates_path.name
            ).repointing
            if repointings is not None and repointing not in repointings:
                continue

            esa_mode = lo_l2.get_esa_mode(load_cdf(histrates_path))
            if esa_mode == map_esa_mode:
                in_esa_mode.add(repointing)
            else:
                logger.info(
                    f"Dropping repoint{repointing}, its ESA mode {esa_mode} is not "
                    f"the ESA mode {map_esa_mode} of the map."
                )

        return in_esa_mode

    def pre_processing(self) -> ProcessingInputCollection:
        """
        Complete pre-processing.

        Extends the base pre-processing by dropping, for map products, the Lo
        science inputs of the pointings that were not taken at the pivot angle
        of the map being made, or not flown in its ESA mode. A pointing is
        dropped whole: its goodtimes give the pivot angle and its histrates the
        ESA mode, and its other inputs go with them.

        Filtering here, rather than during processing, keeps the `Parents`
        attribute of the produced map limited to the files it was made from.

        Returns
        -------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.
        """
        dependencies = super().pre_processing()
        if self.data_level != "l2":
            return dependencies

        try:
            map_descriptor = MapDescriptor.from_string(self.descriptor)
        except ValueError:
            # Not a map product, so there is nothing to select inputs with
            logger.info(
                f"Not filtering inputs by pivot angle or ESA mode, "
                f"{self.descriptor} is not a map descriptor."
            )
            return dependencies

        # The repointings the map is made from, None while nothing has selected
        # them.
        kept: set[int] | None = None
        # A map of no particular pivot angle, e.g. "ilo-ena-h-sf-nsp-...", is not
        # filtered by one.
        if isinstance(map_descriptor.sensor, int):
            kept = self._pointings_at_pivot_angle(dependencies, map_descriptor.sensor)

        # Every Lo map is made in one ESA mode, combined maps included.
        kept = self._pointings_in_esa_mode(
            dependencies, LoConstants.ESA_MODES[map_descriptor.instrument], kept
        )

        filtered_dependencies = ProcessingInputCollection()
        for processing_input in dependencies.get_processing_inputs():
            if (
                processing_input.input_type != ProcessingInputType.SCIENCE_FILE
                or processing_input.source != "lo"
            ):
                filtered_dependencies.add(processing_input)
                continue

            kept_filenames = [
                str(imap_file_path.filename)
                for imap_file_path in processing_input.imap_file_paths
                if imap_file_path.repointing in kept
            ]
            if kept_filenames:
                filtered_dependencies.add(type(processing_input)(*kept_filenames))

        return filtered_dependencies

    def _generate_pivot_kernel(
        self, dependencies: ProcessingInputCollection
    ) -> list[Path]:
        """
        Generate the Lo pivot platform CK for the pointing given by repointing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        list[Path]
            The generated Lo pivot kernel.
        """
        if self.repointing is None:
            raise ValueError(
                "repointing must be provided for pivot-ckernel processing."
            )
        nhk_files = dependencies.get_file_paths(
            source="lo", data_type="l1b", descriptor="nhk"
        )
        if len(nhk_files) != 1:
            raise ValueError(
                f"Unexpected dependencies found for IMAP-Lo pivot-ckernel: "
                f"{nhk_files}. Expected exactly one L1B NHK file."
            )
        # The repoint table provides the pointing start and end times.
        if not dependencies.get_file_paths(data_type=RepointInput.data_type):
            raise ValueError(
                "A repoint table dependency is required for IMAP-Lo pivot-ckernel "
                "processing."
            )
        minor_version = self._resolve_kernel_minor_version(self.descriptor)
        return lo_pivot_kernel.generate_lo_pivot_kernel(
            nhk_files[0], self.repointing, minor_version
        )

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> Sequence[xr.Dataset | Path]:
        """
        Perform IMAP-Lo specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        datasets : Sequence[xarray.Dataset | Path]
            The sequence of processed products.
        """
        print(f"Processing IMAP-Lo {self.data_level}")
        datasets: Sequence[xr.Dataset | Path] = []
        if self.data_level == "l1b" and self.descriptor == "pivot-ckernel":
            datasets = self._generate_pivot_kernel(dependencies)

        elif self.data_level == "l1a":
            # L1A packet / products are 1 to 1. Should only have
            # one dependency file
            science_files = dependencies.get_file_paths(source="lo", data_type="l0")
            if len(science_files) > 1:
                raise ValueError(
                    f"Unexpected dependencies found for IMAP-Lo L1A:"
                    f"{science_files}. Expected only one dependency."
                )
            datasets = lo_l1a.lo_l1a(science_files[0])

        elif self.data_level == "l1b":
            data_dict = {}
            science_files = dependencies.get_file_paths(source="lo", data_type="l1a")
            science_files += dependencies.get_file_paths(source="lo", data_type="l1b")

            ancillary_files = dependencies.get_file_paths(
                source="lo", data_type="ancillary"
            )
            logger.info(f"Science files for L1B: {science_files}")
            for file in science_files:
                dataset = load_cdf(file)
                data_dict[dataset.attrs["Logical_source"]] = dataset
            datasets = lo_l1b.lo_l1b(data_dict, ancillary_files, self.descriptor)

        elif self.data_level == "l1c":
            data_dict = {}
            anc_dependencies: list = dependencies.get_file_paths(
                source="lo", data_type="ancillary"
            )
            science_files = dependencies.get_file_paths(source="lo", descriptor="de")
            science_files += dependencies.get_file_paths(
                source="lo", data_type="l1b", descriptor="goodtimes"
            )
            science_files += dependencies.get_file_paths(
                source="lo", data_type="l1b", descriptor="bgrates"
            )
            science_files += dependencies.get_file_paths(
                source="lo", data_type="l1b", descriptor="histrates"
            )
            for file in science_files:
                dataset = load_cdf(file)
                data_dict[dataset.attrs["Logical_source"]] = dataset
            datasets = lo_l1c.lo_l1c(data_dict, anc_dependencies)

        elif self.data_level == "l2":
            anc_dependencies = dependencies.get_file_paths(data_type="ancillary")

            # Load every pointing of the map window, grouped into the products
            # of each pointing.
            sci_dependencies: dict[int, dict[str, xr.Dataset]] = {}
            for descriptor in lo_l2.REQUIRED_PRODUCTS:
                for file in dependencies.get_file_paths(
                    source="lo", data_type="l1b", descriptor=descriptor
                ):
                    repointing = imap_data_access.ScienceFilePath(file.name).repointing
                    if repointing is None:
                        logger.warning(
                            f"Dropping {file.name}, it covers no single pointing."
                        )
                        continue
                    sci_dependencies.setdefault(repointing, {})[descriptor] = load_cdf(
                        file
                    )

            datasets = lo_l2.lo_l2(sci_dependencies, anc_dependencies, self.descriptor)

        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


class Mag(ProcessInstrument):
    """Process MAG."""

    def do_processing(  # noqa: PLR0912
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform MAG specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        dataset : xr.Dataset
            Xr.Dataset of output files.
        """
        print(f"Processing MAG {self.data_level}")
        datasets: list[xr.Dataset] = []

        dependency_list = dependencies.processing_input

        # If the calibration files have no end date on them, we need to designate
        # one. This ensures we have 3 days past the processing day in the
        # calibration file.

        if self.start_date is not None:
            current_day = np.datetime64(
                f"{self.start_date[:4]}-{self.start_date[4:6]}-{self.start_date[6:]}"
            )
            day_buffer = current_day + np.timedelta64(3, "D")
        else:
            raise ValueError("Start date is not set for MAG L2 processing.")

        if self.data_level == "l1a":
            science_files = dependencies.get_file_paths(source="mag", data_type="l0")
            # File path is expected output file path
            if len(science_files) != 1:
                raise ValueError(
                    f"Unexpected dependencies found for MAG L1A:"
                    f"{dependency_list}. Expected only one dependency."
                )

            datasets = mag_l1a(science_files[0])

        elif self.data_level == "l1b":
            science_files = dependencies.get_file_paths(source="mag", data_type="l1a")
            if len(science_files) != 1:
                raise ValueError(
                    f"Unexpected dependencies found for MAG L1B:"
                    f"{dependency_list}. Expected only one dependency."
                )

            calibration = dependencies.get_processing_inputs(
                descriptor="l1b-calibration"
            )
            if len(calibration) != 1:
                raise ValueError(
                    f"Missing required dependencies for MAG L1B. Need at least one"
                    f"l1b-calibration-matrices file. Received: {dependencies}"
                )

            combined_calibration = MagAncillaryCombiner(calibration[0], day_buffer)

            input_dataset = load_cdf(science_files[0])
            datasets = [
                mag_l1b(
                    input_dataset, current_day, combined_calibration.combined_dataset
                )
            ]

        elif self.data_level == "l1c":
            start_datetime = datetime.strptime(self.start_date, "%Y%m%d")
            science_files = dependencies.get_valid_inputs_for_start_date(
                start_datetime
            ).get_file_paths(source="mag", data_type="l1b")
            input_data = [load_cdf(dep) for dep in science_files]

            # The previous day's L1C may arrive as an extra dependency (delivered by
            # sds-data-manager orchestration) so today's L1C timeline can continue
            # the previous day's cadence and phase across the day boundary.
            previous_day_files = dependencies.get_valid_inputs_for_start_date(
                start_datetime - timedelta(days=1)
            ).get_file_paths(source="mag", data_type="l1c")
            previous_day_dataset = (
                load_cdf(previous_day_files[0]) if previous_day_files else None
            )

            # input_data is the burst mode L1B file, normal mode L1B file, or both,
            # and appears in any order
            if len(input_data) == 1:
                datasets = [
                    mag_l1c(
                        input_data[0],
                        current_day,
                        previous_day_dataset=previous_day_dataset,
                    )
                ]
            elif len(input_data) == 2:
                datasets = [
                    mag_l1c(
                        input_data[0],
                        current_day,
                        input_data[1],
                        previous_day_dataset=previous_day_dataset,
                    )
                ]
            else:
                raise ValueError(
                    f"Invalid current-day dependencies found for MAG L1C:"
                    f"{dependencies}. Expected one or two dependencies."
                )
        elif self.data_level == "l1d":
            science_files = dependencies.get_file_paths(source="mag", data_type="l1c")
            science_files.extend(
                dependencies.get_file_paths(source="mag", data_type="l1b")
            )
            input_data = [load_cdf(dep) for dep in science_files]
            calibration = dependencies.get_processing_inputs(
                descriptor="l1d-calibration"
            )
            combined_calibration = MagAncillaryCombiner(calibration[0], day_buffer)
            datasets = mag_l1d(
                input_data,
                combined_calibration.combined_dataset,
                current_day,
            )

        elif self.data_level == "l2":
            descriptor_no_frame = str.split(self.descriptor, "-")[0]

            # We expect either a norm or a burst input descriptor.
            offsets_desc = f"l2-{descriptor_no_frame}-offsets"
            offsets = dependencies.get_processing_inputs(descriptor=offsets_desc)

            calibration = dependencies.get_processing_inputs(
                descriptor="l2-calibration"
            )

            if (
                len(offsets) != 1
                or len(offsets[0].filename_list) != 1
                or len(calibration) != 1
            ):
                anc_dependencies = dependencies.get_processing_inputs(
                    input_type=ProcessingInputType.ANCILLARY_FILE
                )
                raise ValueError(
                    f"Unexpected dependencies found in MAG L2."
                    f"Expected exactly one offsets dependency input file "
                    f"and at least one calibration file."
                    f"All ancillary dependencies: "
                    f"{anc_dependencies}"
                )

            combined_calibration = MagAncillaryCombiner(calibration[0], day_buffer)
            offset_dataset = load_cdf(offsets[0].imap_file_paths[0].construct_path())

            # The L1B (burst) or L1C (norm) input file is retrieved from the
            # offsets file's Parents attribute, so the L2 vectors always match
            # the exact L1 versions the offsets were generated against. This
            # ignores any L1B/L1C dependencies passed in to processing. If the
            # offsets file has no Parents, fall back to the passed-in
            # dependencies.
            input_files = retrieve_mag_l1_inputs_from_l2_offsets(offset_dataset)
            if input_files:
                input_dataset = load_cdf(input_files[0])
            else:
                science_files = dependencies.get_file_paths(
                    source="mag", data_type="l1b"
                )
                science_files.extend(
                    dependencies.get_file_paths(source="mag", data_type="l1c")
                )
                logger.warning(
                    "Offsets file %s has no Parents attribute; falling back "
                    "to passed-in L1B/L1C dependencies for MAG L2 input.",
                    offsets[0].imap_file_paths[0].construct_path().name,
                )
                input_files = [science_files[0]]
                input_dataset = load_cdf(input_files[0])

            datasets = mag_l2(
                combined_calibration.combined_dataset,
                offset_dataset,
                input_dataset,
                current_day,
                mode=DataMode(descriptor_no_frame.upper()),
            )

            # Record the L1 file actually used (from the offsets file's
            # Parents) in place of the passed-in L1B/L1C dependencies, so the
            # product provenance matches the data that went into it.
            # post_processing leaves an existing Parents attribute untouched.
            l2_parents = [
                file_path.name
                for file_path in dependencies.get_file_paths()
                if not file_path.name.startswith(("imap_mag_l1b_", "imap_mag_l1c_"))
            ]
            l2_parents.append(input_files[0].name)
            for dataset in datasets:
                dataset.attrs["Parents"] = l2_parents
        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        for ds in datasets:
            if "raw" not in ds.attrs["Logical_source"] and not np.all(
                ds["epoch"].values[1:] > ds["epoch"].values[:-1]
            ):
                logger.warning(
                    f"Timestamps for output file {ds.attrs['Logical_source']} are not "
                    f"monotonically increasing."
                )

        # Will raise an error if any timestamps are outside the current day
        check_epochs_within_day_offsets(datasets, current_day)

        return datasets

    def post_processing(
        self,
        processed_data: Sequence[xr.Dataset | Path],
        dependencies: ProcessingInputCollection,
    ) -> list[Path]:
        """
        Override the post-processing method to handle ancillary file upload.

        This will retrieve any datasets with Logical_source matching
        ancillary_identifiers, and write them out to filenames, which will then be
        passed to super().post_processing(). This means write_cdf will be skipped for
        ancillary files ONLY.

        Parameters
        ----------
        processed_data : Sequence[xarray.Dataset | Path]
            A sequence of datasets (products) and paths produced by the do_processing
            method.
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        list[Path]
            List of paths to CDF files produced.
        """
        ancillary_identifiers = [
            "imap_mag_l1d_gradiometry-offsets-burst",
            "imap_mag_l1d_gradiometry-offsets-norm",
            "imap_mag_l1d_spin-offsets",
        ]

        processed_data_out = list(processed_data)
        for index, dataset in enumerate(processed_data):
            if isinstance(dataset, xr.Dataset):
                logical_source = dataset.attrs["Logical_source"]
                if logical_source in ancillary_identifiers:
                    # Skip write_cdf
                    instrument, _data_level, descriptor = dataset.attrs[
                        "Logical_source"
                    ].split("_")[1:]
                    start_date = self.start_date
                    # Ancillary filenames only support the minor-only (vXXX)
                    # version format, so render the resolved version that way.
                    resolved_version = self._resolve_version(descriptor)
                    version = str(Version(None, resolved_version.minor))

                    output_filepath = (
                        imap_data_access.AncillaryFilePath.generate_from_inputs(
                            instrument=instrument,
                            descriptor=descriptor,
                            version=version,
                            extension="cdf",
                            start_time=start_date,
                            end_time=start_date,
                        ).filename
                    )

                    try:
                        # write file to CDF
                        xarray_to_cdf(
                            dataset,
                            output_filepath,
                            terminate_on_warning=False,
                            istp=False,
                        )
                        # update the dataset in processed_data to point to a path
                        processed_data_out[index] = output_filepath
                    except (ValueError, TypeError, ISTPError) as e:
                        # Don't fail for any reason for ancillary files
                        logger.warning(f"Hit error {e} when creating {output_filepath}")
                        continue

        return super().post_processing(processed_data_out, dependencies)


class Spacecraft(ProcessInstrument):
    """Process Spacecraft data."""

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset | Path]:
        """
        Perform Spacecraft specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        datasets : list[xarray.Dataset | Path]
            The list of processed products.
        """
        print(f"Processing Spacecraft {self.data_level}")
        processed_dataset: list[xr.Dataset | Path] = []
        if self.descriptor == "quaternions":
            # File path is expected output file path
            input_files = dependencies.get_file_paths(source="spacecraft")
            if len(input_files) > 1:
                raise ValueError(
                    f"Unexpected dependencies found for Spacecraft L1A: "
                    f"{input_files}. Expected only one dependency."
                )
            datasets = list(quaternions.process_quaternions(input_files[0]))
            processed_dataset.extend(datasets)
        elif self.descriptor == "pointing-attitude":
            if self.start_date is None:
                raise ValueError(
                    "start_date must be provided for pointing-attitude processing."
                )
            spice_inputs = dependencies.get_file_paths(
                data_type=SPICESource.SPICE.value
            )
            ah_paths = [path for path in spice_inputs if ".ah" in path.suffixes]
            minor_version = self._resolve_kernel_minor_version(self.descriptor)
            pointing_kernel_paths = pointing_frame.generate_pointing_attitude_kernel(
                ah_paths, self.start_date, minor_version
            )
            processed_dataset.extend(pointing_kernel_paths)
        else:
            raise NotImplementedError(
                f"Spacecraft processing not implemented for level {self.data_level}"
            )
        return processed_dataset


class Swapi(ProcessInstrument):
    """Process SWAPI."""

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform SWAPI specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        dataset : xr.Dataset
            Xr.Dataset of products.
        """
        print(f"Processing SWAPI {self.data_level}")
        datasets: list[xr.Dataset] = []

        dependency_list = dependencies.processing_input
        if self.data_level in ["l1", "l1a"]:
            # For science, we expect l0 raw file and L1 housekeeping file
            if self.descriptor == "sci" and len(dependency_list) != 3:
                raise ValueError(
                    f"Unexpected dependencies found for SWAPI L1 science:"
                    f"{dependency_list}. Expected only three dependencies,"
                    "HK, L0 and time kernels."
                )
            # For housekeeping, we expect only L0 raw file
            if self.descriptor == "hk" and len(dependency_list) != 2:
                raise ValueError(
                    f"Unexpected dependencies found for SWAPI L1 housekeeping:"
                    f"{dependency_list}. Expected only two dependenccies,"
                    "L0 and time kernels."
                )

            # process science or housekeeping data
            datasets = swapi_l1(dependencies, descriptor=self.descriptor)
            for i, ds in enumerate(datasets):
                datasets[i] = filter_day_boundary_data(ds, self.start_date)
        elif self.data_level == "l2":
            if len(dependency_list) != 3:
                raise ValueError(
                    f"Unexpected dependencies found for SWAPI L2:"
                    f"{dependency_list}. Expected 3 dependencies."
                )
            # process data
            science_files = dependencies.get_file_paths(
                source="swapi", descriptor="sci"
            )
            esa_table_files = dependencies.get_file_paths(
                source="swapi", descriptor="esa-unit-conversion"
            )
            lut_notes_files = dependencies.get_file_paths(
                source="swapi", descriptor="lut-notes"
            )
            esa_table_df = read_swapi_lut_table(esa_table_files[0])
            lut_notes_df = read_swapi_lut_table(lut_notes_files[0])
            l1_dataset = load_cdf(science_files[0])
            datasets = [swapi_l2(l1_dataset, esa_table_df, lut_notes_df)]
        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


class Swe(ProcessInstrument):
    """Process SWE."""

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform SWE specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        dataset : xr.Dataset
            Path to cdf file.
        """
        print(f"Processing SWE {self.data_level}")
        datasets: list[xr.Dataset] = []

        dependency_list = dependencies.processing_input
        if self.data_level == "l1a":
            if len(dependency_list) != 2:
                raise ValueError(
                    f"Unexpected dependencies found for SWE L1A:"
                    f"{dependency_list}. Expected only two dependencies."
                    "L0 data and time kernels."
                )
            science_files = dependencies.get_file_paths(source="swe")
            datasets = swe_l1a(str(science_files[0]))
            for i, ds in enumerate(datasets):
                datasets[i] = filter_day_boundary_data(ds, self.start_date)
            # Right now, we only process science data. Therefore,
            # we expect only one dataset to be returned.

        elif self.data_level == "l1b" and self.descriptor == "sci":
            if len(dependency_list) != 5:
                raise ValueError(
                    f"Unexpected dependencies found for SWE L1B:"
                    f"{dependency_list}. Expected exactly five dependencies."
                    "L1A science, in-fligth cal, esa LUT, EU conversion and "
                    "time kernels."
                )

            science_files = dependencies.get_file_paths("swe", "sci")
            if len(science_files) > 1:
                raise ValueError(
                    "Multiple science files processing is not supported for SWE L1B."
                )

            datasets = swe_l1b(dependencies)
        elif self.data_level == "l1b" and self.descriptor == "hk":
            if len(dependency_list) != 2:
                raise ValueError(
                    f"Unexpected dependencies found for SWE L1B HK:"
                    f"{dependency_list}. Expected exactly two dependencies."
                    "L0 data and time kernels."
                )
            # process data
            datasets = swe_l1b(dependencies)
        elif self.data_level == "l2":
            if len(dependency_list) != 2:
                raise ValueError(
                    f"Unexpected dependencies found for SWE L2:"
                    f"{dependency_list}. Expected exactly two dependencies."
                    "L1B science and spin data."
                )
            # process data
            science_files = dependencies.get_file_paths(source="swe", descriptor="sci")
            if len(science_files) > 1:
                raise ValueError(
                    "Multiple science files processing is not supported for SWE L2."
                )
            l1b_datasets = load_cdf(science_files[0])
            datasets = [swe_l2(l1b_datasets)]
        else:
            print("Did not recognize data level. No processing done.")
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


class Ultra(ProcessInstrument):
    """Process IMAP-Ultra."""

    def do_processing(
        self, dependencies: ProcessingInputCollection
    ) -> list[xr.Dataset]:
        """
        Perform IMAP-Ultra specific processing.

        Parameters
        ----------
        dependencies : ProcessingInputCollection
            Object containing dependencies to process.

        Returns
        -------
        datasets : xr.Dataset
            Xr.Dataset of products.
        """
        print(f"Processing IMAP-Ultra {self.data_level}")
        datasets: list[xr.Dataset] = []

        if self.data_level == "l1a":
            science_files = dependencies.get_file_paths(source="ultra")
            if len(science_files) != 1:
                raise ValueError(
                    f"Unexpected science_files found for ULTRA L1A:"
                    f"{science_files}. Expected only one dependency."
                )
            datasets = ultra_l1a.ultra_l1a(science_files[0], create_derived_l1b=True)
        elif self.data_level == "l1b":
            if self.repointing is None:
                raise ValueError(
                    "Repointing must be provided for ULTRA L1b processing."
                )
            science_files = dependencies.get_file_paths(source="ultra", data_type="l1a")
            l1a_dict = {
                dataset.attrs["Logical_source"]: dataset
                for dataset in [load_cdf(sci_file) for sci_file in science_files]
            }
            science_files = dependencies.get_file_paths(source="ultra", data_type="l1b")
            l1b_dict = {
                dataset.attrs["Logical_source"]: dataset
                for dataset in [load_cdf(sci_file) for sci_file in science_files]
            }
            combined = {**l1a_dict, **l1b_dict}
            anc_paths = dependencies.get_file_paths(data_type="ancillary")
            ancillary_files = {}
            for path in anc_paths:
                ancillary_files[path.stem.split("_")[2]] = path
            datasets = ultra_l1b.ultra_l1b(combined, ancillary_files, self.repointing)
        elif self.data_level == "l1c":
            science_files = dependencies.get_file_paths(source="ultra", data_type="l1a")
            l1a_dict = {
                dataset.attrs["Logical_source"]: dataset
                for dataset in [load_cdf(sci_file) for sci_file in science_files]
            }
            science_files = dependencies.get_file_paths(source="ultra", data_type="l1b")
            l1b_dict = {
                # TODO remove
                dataset.attrs["Logical_source"].replace(
                    "cullingmask", "goodtimes"
                ): dataset
                for dataset in [load_cdf(sci_file) for sci_file in science_files]
            }
            combined = {**l1a_dict, **l1b_dict}
            anc_paths = dependencies.get_file_paths(data_type="ancillary")
            ancillary_files = {}
            for path in anc_paths:
                ancillary_files[path.stem.split("_")[2]] = path
            datasets = ultra_l1c.ultra_l1c(combined, ancillary_files, self.descriptor)
        elif self.data_level == "l2":
            all_pset_filepaths = dependencies.get_file_paths(
                source="ultra", descriptor="pset"
            )
            energy_ancilary_files = dependencies.get_file_paths(
                data_type="ancillary", descriptor="l2-energy-bin-group-sizes"
            )
            energy_bin_edges_file = (
                None if energy_ancilary_files == [] else energy_ancilary_files[0]
            )
            # There can be many PSET files, so avoid reading them all in.
            # The filename stem (logical_file_id) contains
            # all the information needed in the key.
            data_dict = {
                pset_filepath.stem: pset_filepath
                for pset_filepath in all_pset_filepaths
            }
            datasets = ultra_l2.ultra_l2(
                data_dict,
                descriptor=self.descriptor,
                energy_bin_edges_file=energy_bin_edges_file,
            )
        else:
            raise NotImplementedError(
                f"Unrecognized data level for {type(self).__name__}:  {self.data_level}"
            )

        return datasets


def main() -> None:
    """
    Run the processing for a specific instrument & data level.

    Set up the command line arguments, parse them, and then invoke the
    appropriate instrument processing function.
    """
    # NOTE: This is to allow the cli script to be installed and reference
    #       this function for an entrypoint.
    args = _parse_args()

    _validate_args(args)
    cls = getattr(sys.modules[__name__], args.instrument.capitalize())
    instrument = cls(
        args.data_level,
        args.descriptor,
        args.dependency,
        args.start_date,
        args.repointing,
        args.version,
        args.upload_to_sdc,
    )
    instrument.process()


if __name__ == "__main__":
    main()
