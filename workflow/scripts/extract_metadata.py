"""
Snakemake script for the metadata stage (between convert and fix).

Copies the converted session (NIfTI files are hard-linked when possible, since
they are not changed), then adds DICOM header information that dcm2niix does
not write to the sidecars, plus side files such as .bval/.bvec/.bmat
(see lib.dicom_metadata). The DICOMs are the tar files heudiconv converted:
the prepdicom-stage tar when there is one, otherwise the downloaded tar.

Writes a QC summary (one entry per sidecar) for the aggregate report.
"""

# ruff: noqa: E402

import json
import os
import shutil
from pathlib import Path

from lib import utils

log_file = snakemake.log[0] if snakemake.log else None
logger = utils.setup_logger(log_file)

from lib.dicom_metadata import add_session_metadata


def copy_or_link(src, dst):
    """Hard-link NIfTI files (not edited here); copy the rest, writable."""
    if src.endswith((".nii", ".nii.gz")):
        try:
            os.link(src, dst)
            return dst
        except OSError:
            pass  # e.g. another file system
    shutil.copyfile(src, dst)
    return dst


def main():
    src = Path(snakemake.input.bids_subj_dir)
    dst = Path(snakemake.output.bids_subj_dir)
    prepdicom_dir = snakemake.input.get("prepdicom_dir")
    tar_files = utils.find_tar_files(snakemake.input.dicoms_dir, prepdicom_dir)
    if not tar_files:
        raise FileNotFoundError(f"No tar files found in {snakemake.input.dicoms_dir}")

    logger.info(f"Copying {src} -> {dst}")
    shutil.copytree(src, dst, copy_function=copy_or_link)
    logger.info(f"DICOMs: {', '.join(str(t) for t in tar_files)}")
    entries = add_session_metadata(dst, tar_files)

    summary = {
        "subject": snakemake.wildcards.subject,
        "session": snakemake.wildcards.session,
        "tar_files": [str(t) for t in tar_files],
        "sidecars": entries,
    }
    out = Path(snakemake.output.summary)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(summary, indent=2))


main()
