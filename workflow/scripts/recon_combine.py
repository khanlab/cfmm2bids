"""
Snakemake script for the recon stage (after the fix stage, and gradcorrect if enabled).

Combines coils and/or double samples for one subject/session:

- recon.coil_combine: true  -> coil_combine()
- recon.dsamp_combine: true -> dsamp_combine()

Coil combination always runs first. When both are enabled, the coil-combined
files are written to a temporary folder, double samples are then combined
from there, and only the final result is kept in the output folder.
"""

# ruff: noqa: E402

import shutil
import tempfile
from pathlib import Path

from lib import utils

log_file = snakemake.log[0] if snakemake.log else None
logger = utils.setup_logger(log_file)


def coil_combine(in_dir: Path, out_dir: Path) -> None:
    """
    Combine coils for the series in in_dir (a BIDS sub-*/ses-* folder), and
    write the results to out_dir, keeping the same relative paths.
    """
    raise NotImplementedError("coil_combine is not implemented yet")


def dsamp_combine(in_dir: Path, out_dir: Path) -> None:
    """
    Combine double samples for the series in in_dir (a BIDS sub-*/ses-* folder),
    and write the results to out_dir, keeping the same relative paths.
    """
    raise NotImplementedError("dsamp_combine is not implemented yet")


def main():
    in_dir = Path(snakemake.input.bids_subj_dir)
    out_dir = Path(snakemake.output.bids_subj_dir)

    steps = [
        step
        for step, enabled in [
            (coil_combine, snakemake.params.coil_combine),
            (dsamp_combine, snakemake.params.dsamp_combine),
        ]
        if enabled
    ]
    if not steps:
        raise ValueError("recon_combine ran with no recon option enabled")

    # Intermediate results go to a temporary folder next to the output
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{out_dir.name}_", dir=out_dir.parent))
    try:
        src = in_dir
        for i, step in enumerate(steps):
            dst = out_dir if i == len(steps) - 1 else tmp_dir / step.__name__
            dst.mkdir(parents=True, exist_ok=True)
            logger.info(f"{step.__name__}: {src} -> {dst}")
            step(src, dst)
            src = dst
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


main()
