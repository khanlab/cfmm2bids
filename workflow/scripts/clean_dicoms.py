"""
Snakemake script for the clean stage (between download and convert).

Only runs when clean_dicom is true. For each downloaded tar file, every series
is checked (header only). If any series is complex and so is split (see
lib.split_dicom.needs_split), a new tar of the same name is written where those
series are replaced by their split files. Tar files with nothing to split are
not written: later stages use the downloaded tar instead (lib.utils.find_tar_files).
"""

# ruff: noqa: E402

import shutil
import tarfile
from pathlib import Path, PurePosixPath

from lib import utils

log_file = snakemake.log[0] if snakemake.log else None
logger = utils.setup_logger(log_file)

from lib.split_dicom import (
    DicomSource,
    needs_split,
    read_shared_header,
    split_bruker_dicoms,
)


def is_uncompressed_tar(tar_file: Path) -> bool:
    try:
        with tarfile.open(tar_file, "r:"):
            return True
    except tarfile.ReadError:
        return False


def dicom_members_by_series(tf: tarfile.TarFile) -> dict:
    """Group the .dcm members of a tar by their folder (one folder per series)."""
    series = {}
    for member in tf.getmembers():
        if member.isfile() and member.name.lower().endswith(".dcm"):
            series.setdefault(str(PurePosixPath(member.name).parent), []).append(member)
    for members in series.values():
        members.sort(key=lambda m: m.name)
    return series


def find_series_to_split(tar_file: Path) -> dict:
    """Return {series folder: [members]} for the series that need splitting."""
    to_split = {}
    with tarfile.open(tar_file) as tf:
        for series_dir, members in dicom_members_by_series(tf).items():
            # A large series can be stored across several files
            headers = [read_shared_header(tf.extractfile(m)) for m in members]
            reason = needs_split(headers)
            if reason:
                logger.info(
                    f"{series_dir}: {headers[0].get('SeriesDescription', '')} "
                    f"needs splitting ({reason})"
                )
                to_split[series_dir] = members
    return to_split


def get_sources(tar_file, tf, members, work_dir, uncompressed):
    """
    DicomSource for each member. For an uncompressed tar the frames are read
    from the tar directly; otherwise the members are extracted to work_dir.
    """
    if uncompressed:
        return [DicomSource(tar_file, m.offset_data, m.name) for m in members]

    work_dir.mkdir(parents=True, exist_ok=True)
    sources = []
    for m in members:
        out_path = work_dir / PurePosixPath(m.name).name
        with tf.extractfile(m) as src, open(out_path, "wb") as dst:
            shutil.copyfileobj(src, dst, length=16 * 1024 * 1024)
        sources.append(DicomSource(out_path, 0, m.name))
    return sources


def write_clean_tar(tar_file: Path, out_tar: Path, to_split: dict, work_dir: Path):
    """Write out_tar: a copy of tar_file with the series in to_split replaced."""
    uncompressed = is_uncompressed_tar(tar_file)

    # Split each series into its own folder in work_dir
    split_files = {}
    with tarfile.open(tar_file) as tf:
        for i, (series_dir, members) in enumerate(to_split.items()):
            series_work = work_dir / f"series_{i}"
            sources = get_sources(
                tar_file, tf, members, series_work / "in", uncompressed
            )
            split_files[series_dir] = split_bruker_dicoms(
                sources, series_work / "out", logger=logger
            )
            shutil.rmtree(series_work / "in", ignore_errors=True)

    # Copy every member, putting the split files in place of the originals
    logger.info(f"Writing {out_tar}")
    with (
        tarfile.open(tar_file) as tin,
        tarfile.open(out_tar, "w", format=tarfile.PAX_FORMAT) as tout,
    ):
        added = set()
        for member in tin:
            series_dir = str(PurePosixPath(member.name).parent)
            if series_dir in split_files and member.name.lower().endswith(".dcm"):
                # Drop the original; add the split files where the series first appears
                if series_dir not in added:
                    for path in split_files[series_dir]:
                        arcname = str(PurePosixPath(series_dir) / path.name)
                        tout.add(path, arcname=arcname)
                        logger.info(f"  added {arcname}")
                    added.add(series_dir)
                continue
            fileobj = tin.extractfile(member) if member.isfile() else None
            tout.addfile(member, fileobj)


def clean_tar_file(tar_file: Path, output_dir: Path) -> None:
    logger.info(f"Checking {tar_file}")
    to_split = find_series_to_split(tar_file)
    if not to_split:
        logger.info("No series need splitting; the downloaded tar file is used")
        return

    work_dir = output_dir / f".work_{tar_file.name}"
    try:
        write_clean_tar(tar_file, output_dir / tar_file.name, to_split, work_dir)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def main():
    input_dir = Path(snakemake.input.dicoms_dir)
    output_dir = Path(snakemake.output.dicoms_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    tar_files = sorted(input_dir.glob("*.tar*"))
    if not tar_files:
        raise FileNotFoundError(f"No tar files found in {input_dir}")

    for tar_file in tar_files:
        clean_tar_file(tar_file, output_dir)


main()
