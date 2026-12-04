"""
Snakemake script for the clean stage (between download and convert).

- clean_dicom: false -> symlink each download-stage tar file into the output dir
- clean_dicom: true  -> write cleaned tar file(s) into the output dir
"""

# ruff: noqa: E402

import os
from pathlib import Path

from lib import utils

log_file = snakemake.log[0] if snakemake.log else None
logger = utils.setup_logger(log_file)


def link_tar_files(input_dir: Path, output_dir: Path) -> None:
    """Create relative symlinks in output_dir to every tar file in input_dir."""
    for tar_file in sorted(input_dir.glob("*.tar*")):
        symlink_path = output_dir / tar_file.name
        relative_target = os.path.relpath(tar_file, output_dir)
        symlink_path.symlink_to(relative_target)
        logger.info(f"Linked {symlink_path} -> {relative_target}")


def clean_tar_files(input_dir: Path, output_dir: Path) -> None:
    """Write cleaned copies of every tar file in input_dir to output_dir."""
    raise NotImplementedError("clean_dicom: true is not implemented yet")


def main():
    input_dir = Path(snakemake.input.dicoms_dir)
    output_dir = Path(snakemake.output.dicoms_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if snakemake.params.clean_dicom:
        logger.info(f"Cleaning DICOM tar files from {input_dir}")
        clean_tar_files(input_dir, output_dir)
    else:
        logger.info(f"clean_dicom is false; linking tar files from {input_dir}")
        link_tar_files(input_dir, output_dir)


main()
