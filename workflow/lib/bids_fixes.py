# workflow/lib/bids_fixes.py

"""
bids_fixes.py — Library of dataset fix functions.
Each fix function operates on a Path and a fix specification dict.
They are auto-registered via the @register_fix decorator.
"""

import hashlib
import json
import logging
import math
import re
import shutil
from collections.abc import Callable
from glob import glob
from pathlib import Path
from typing import Any, Literal

import nibabel as nib
import numpy as np

from . import utils

logger = logging.getLogger(__name__)

# --- global registry ---
FIX_REGISTRY: dict[str, dict[str, Any]] = {}


def register_fix(
    name: str | None = None,
    grouped: bool = False,
    scope: Literal["path", "session"] = "path",
    inputs: Callable[[dict, str, str], list[dict]] | None = None,
):
    """Decorator to register a fix function.

    Stored metadata (FIX_REGISTRY[name]):
      {
        "func": <callable>,
        "grouped": bool,
        "scope": "path" | "session",
        "inputs": <callable> | None,
      }

    grouped=True -> runner should call func(list_of_paths, ctx)
    grouped=False -> runner should call func(path, ctx) for each match

    inputs -> optional resolver ``inputs(spec, subject, session) -> list[dict]``
    describing files outside the BIDS dataset that the fix reads. Each row has
    at least ``status`` ("found" | "missing" | "multiple_matches"), ``path``,
    ``src_pattern`` and ``required``. Resolvers must not raise for missing
    files; ``get_fix_inputs`` decides what is fatal. The Snakefile declares the
    found paths as inputs of ``post_convert_fix`` so that Snakemake checks they
    exist and reruns the fix when they change, and writes all rows to a QC TSV.
    """
    if scope not in {"path", "session"}:
        raise ValueError(f"Invalid fix scope: {scope}")
    if inputs is not None and not callable(inputs):
        raise ValueError("Fix 'inputs' resolver must be callable")

    def decorator(func: Callable):
        fix_name = name or func.__name__
        meta = {
            "func": func,
            "grouped": bool(grouped),
            "scope": scope,
            "inputs": inputs,
        }
        FIX_REGISTRY[fix_name] = meta
        return func

    return decorator


def get_fix_input_status(
    fixes: list[dict] | None, subject: str, session: str
) -> list[dict]:
    """Describe every external input declared by the configured fixes.

    Returns one row per source pattern (found, missing or ambiguous) with the
    fix name/action and subject/session added, for QC reporting. Never raises
    for missing files; raises ``ValueError`` for unknown fix actions or
    invalid fix specs.
    """
    rows: list[dict] = []
    for fix in fixes or []:
        action = fix.get("action")
        meta = FIX_REGISTRY.get(action)
        if meta is None:
            raise ValueError(f"Unknown fix type: {action}")
        resolver = meta.get("inputs")
        if resolver is None:
            continue
        for row in resolver(fix, subject, session):
            rows.append(
                {
                    "subject": subject,
                    "session": session,
                    "fix": fix.get("name", action),
                    "action": action,
                    **row,
                }
            )
    return rows


def get_fix_inputs(fixes: list[dict] | None, subject: str, session: str) -> list[str]:
    """Collect external input files declared by the configured fixes.

    Returns the found paths (for use as Snakemake inputs). Raises
    ``FileNotFoundError`` listing *all* missing required sources for the
    session, and ``ValueError`` if any source pattern matches more than one
    file, so problems surface when the DAG is built rather than inside a job.
    """
    rows = get_fix_input_status(fixes, subject, session)

    ambiguous = [r for r in rows if r["status"] == "multiple_matches"]
    if ambiguous:
        details = "\n".join(f"  [{r['fix']}] {r['src_pattern']}" for r in ambiguous)
        raise ValueError(
            f"sub-{subject}_ses-{session}: fix source patterns matched more than "
            f"one file (expected exactly 1):\n{details}"
        )

    missing = [r for r in rows if r["status"] == "missing" and r["required"]]
    if missing:
        details = "\n".join(f"  [{r['fix']}] {r['src_pattern']}" for r in missing)
        raise FileNotFoundError(
            f"sub-{subject}_ses-{session}: {len(missing)} required fix source(s) "
            f"missing (set 'required: false' to make them optional):\n{details}"
        )

    files: list[str] = []
    for r in rows:
        if r["status"] == "found" and r["path"] not in files:
            files.append(r["path"])
    return files


# --- fix implementations ---


@register_fix("remove")
def remove_file(path: Path, spec: dict) -> bool:
    """Remove the file entirely."""
    path.unlink(missing_ok=True)
    return True


@register_fix("update_json")
def update_json(path: Path, spec: dict) -> bool:
    """Update JSON file fields according to `updates` dict."""
    if path.suffix != ".json":
        return False
    updates = spec.get("updates", {})
    with open(path) as f:
        data = json.load(f)
    data.update(updates)
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    return True


@register_fix("rename_json_keys")
def rename_json_keys(path: Path, spec: dict) -> bool:
    """Rename keys in a JSON sidecar according to a `rename` mapping.

    For each ``old: new`` pair in ``rename``, when ``old`` is present its
    value is moved to ``new`` (overwriting ``new`` if already present) and
    ``old`` is removed.  Pairs whose ``old`` key is absent are skipped, so the
    fix is idempotent.  Returns ``True`` only when at least one key was
    actually renamed.
    """
    if path.suffix != ".json":
        return False
    rename = spec.get("rename", {})
    if not rename:
        return False
    with open(path) as f:
        data = json.load(f)
    changed = False
    for old, new in rename.items():
        if old in data:
            data[new] = data.pop(old)
            changed = True
    if not changed:
        return False
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    return True


def resolve_copy_pairs(
    spec: dict, status: list[dict] | None = None
) -> list[tuple[Path, Path]]:
    """Resolve ``copy_from_path`` src/dst templates into concrete pairs.

    Returns a list of ``(src_path, dst_rel)`` where ``src_path`` is the single
    absolute file matched by the ``src`` glob and ``dst_rel`` is relative to the
    session directory. Shared by the fix itself and by its Snakemake input
    resolver, so the files Snakemake tracks are exactly the files copied.

    Raises ``FileNotFoundError`` if a required source has no match and
    ``ValueError`` for invalid specs or ambiguous (multiple) matches.

    If ``status`` is a list, one row per source pattern is appended to it
    (``status`` = found / missing / multiple_matches) and missing or ambiguous
    sources are skipped instead of raising. Invalid specs still raise.
    """
    subject = str(spec.get("subject", ""))
    session = str(spec.get("session", ""))

    src_template = spec.get("src", "")
    dst_template = spec.get("dst", "")
    required = bool(spec.get("required", True))

    if not src_template or not dst_template:
        raise ValueError("copy_from_path requires both 'src' and 'dst'")
    if isinstance(src_template, list) != isinstance(dst_template, list):
        raise ValueError(
            "copy_from_path 'src' and 'dst' must both be strings or both be lists"
        )

    if isinstance(src_template, str):
        src_templates = [src_template]
    elif isinstance(src_template, list) and all(
        isinstance(item, str) for item in src_template
    ):
        src_templates = src_template
    else:
        raise ValueError("copy_from_path 'src' must be a string or list of strings")

    if isinstance(dst_template, str):
        dst_templates = [dst_template]
    elif isinstance(dst_template, list) and all(
        isinstance(item, str) for item in dst_template
    ):
        dst_templates = dst_template
    else:
        raise ValueError("copy_from_path 'dst' must be a string or list of strings")

    if len(src_templates) != len(dst_templates):
        raise ValueError(
            "copy_from_path requires 'src' and 'dst' lists to have the same length"
        )

    pairs: list[tuple[Path, Path]] = []
    for one_src_template, one_dst_template in zip(
        src_templates, dst_templates, strict=True
    ):
        if (
            "{subject}" in one_src_template or "{subject}" in one_dst_template
        ) and not subject:
            raise ValueError("copy_from_path requires 'subject' for templated src/dst")
        if (
            "{session}" in one_src_template or "{session}" in one_dst_template
        ) and not session:
            raise ValueError("copy_from_path requires 'session' for templated src/dst")

        try:
            src_pattern = one_src_template.format(subject=subject, session=session)
            dst_rel = Path(one_dst_template.format(subject=subject, session=session))
        except KeyError as exc:
            raise ValueError(f"copy_from_path template key missing: {exc}") from exc

        if not Path(src_pattern).is_absolute():
            raise ValueError("copy_from_path 'src' must be an absolute path")

        if dst_rel.is_absolute():
            raise ValueError(
                "copy_from_path 'dst' must be relative to the session directory"
            )
        if ".." in dst_rel.parts:
            raise ValueError("copy_from_path 'dst' cannot include '..' path segments")

        matches = sorted(glob(src_pattern, recursive=True))
        if status is not None:
            if len(matches) == 1:
                state = "found"
            elif matches:
                state = "multiple_matches"
            else:
                state = "missing"
            status.append(
                {
                    "status": state,
                    "required": required,
                    "src_pattern": src_pattern,
                    "dst": str(dst_rel),
                    "path": ";".join(matches),
                }
            )
            if state != "found":
                continue

        if len(matches) == 0:
            msg = f"copy_from_path: no matches for source pattern: {src_pattern}"
            if required:
                raise FileNotFoundError(msg)
            logger.warning(msg)
            continue

        if len(matches) > 1:
            raise ValueError(
                f"copy_from_path expected 1 match for '{src_pattern}', got {len(matches)}"
            )

        pairs.append((Path(matches[0]), dst_rel))

    return pairs


def _copy_from_path_inputs(spec: dict, subject: str, session: str) -> list[dict]:
    """Input resolver for ``copy_from_path``: one status row per source pattern."""
    rows: list[dict] = []
    resolve_copy_pairs({**spec, "subject": subject, "session": session}, rows)
    return rows


@register_fix("copy_from_path", scope="session", inputs=_copy_from_path_inputs)
def copy_from_path(session_dir: Path, spec: dict) -> int:
    """Copy one file from a globbed custom source path into the BIDS session directory.

    Uses shell-style glob syntax in ``src`` (`*`, `?`, `[abc]`, `**`).
    Recursive matching requires ``**`` in the source pattern.
    ``src``/``dst`` can each be either a single string or a list of strings.
    Lists are processed as zipped pairs.

    The matched source files are also declared as Snakemake inputs (see
    ``_copy_from_path_inputs``), so missing or updated sources are tracked.
    """
    resolved_session = session_dir.resolve()
    operations: list[tuple[Path, Path]] = []
    for src_path, dst_rel in resolve_copy_pairs(spec):
        dst_path = session_dir / dst_rel
        if not dst_path.resolve().is_relative_to(resolved_session):
            raise ValueError("copy_from_path destination escapes the session directory")
        operations.append((src_path, dst_path))

    for src_path, dst_path in operations:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_path, dst_path)
        logger.info(f"copy_from_path: copied {src_path} -> {dst_path}")

    return len(operations)


@register_fix("regenerate_scans_tsv")
def regenerate_scans_tsv(path: Path, spec: dict) -> bool:
    """Rebuild a ``*_scans.tsv`` so its ``filename`` column matches the files
    actually present after all renaming/splitting fixes.

    ``path`` is the existing (heudiconv-generated) ``*_scans.tsv``.  Its rows
    still point at pre-rename filenames, but their ``acq_time`` values are the
    only record of acquisition order and timing, so they are harvested and
    re-attached to the current files by matching each file's sidecar
    ``AcquisitionTime`` (time-of-day) against the original ``acq_time``.

    Every imaging file (``*.nii`` / ``*.nii.gz``) under the session directory
    is listed once, sorted by ``acq_time`` (row order = acquisition order).
    Files with no matchable acquisition time (e.g. derived images) get
    ``acq_time`` = ``n/a`` and sort last.  The path convention (session- vs
    subject-relative) is inherited from the original file.

    Spec fields
    -----------
    datatypes : list[str], optional
        Restrict listed files to these datatype folders (e.g. ``["anat",
        "dwi"]``).  Defaults to every datatype folder found.
    """
    if not path.name.endswith("_scans.tsv"):
        return False

    session_dir = path.parent

    def time_of_day(value: str) -> str:
        """HH:MM:SS from 'YYYY-MM-DDThh:mm:ss[.ffffff]' or 'hh:mm:ss[.ffffff]'."""
        s = value.strip()
        if not s or s == "n/a":
            return ""
        if "T" in s:
            s = s.split("T", 1)[1]
        return s.split(".", 1)[0][:8]

    # 1. Harvest acq_time (keyed by time-of-day) and detect path convention.
    time_to_acqtime: dict[str, str] = {}
    subject_relative = False
    lines = path.read_text().splitlines()
    if lines:
        header = lines[0].split("\t")
        if "filename" in header:
            fn_idx = header.index("filename")
            at_idx = header.index("acq_time") if "acq_time" in header else None
            for line in lines[1:]:
                cells = line.split("\t")
                if len(cells) <= fn_idx or not cells[fn_idx].strip():
                    continue
                subject_relative = cells[fn_idx].strip().startswith("ses-")
                if at_idx is not None and len(cells) > at_idx:
                    acq_time = cells[at_idx].strip()
                    key = time_of_day(acq_time)
                    if key and acq_time not in ("", "n/a"):
                        time_to_acqtime.setdefault(key, acq_time)

    base_dir = session_dir.parent if subject_relative else session_dir

    # 2. Collect current imaging files (optionally restricted to datatypes).
    datatypes = spec.get("datatypes")
    nii_files = sorted(
        p
        for p in session_dir.rglob("*.nii*")
        if p.name.endswith((".nii", ".nii.gz"))
        and (datatypes is None or p.parent.name in set(datatypes))
    )
    if not nii_files:
        logger.warning(f"regenerate_scans_tsv: no imaging files under {session_dir}")
        return False

    # 3. Attach acq_time via each file's sidecar AcquisitionTime.
    rows: list[tuple[str, str]] = []
    for nii in nii_files:
        rel = nii.relative_to(base_dir).as_posix()
        json_path = (
            nii.with_suffix("").with_suffix(".json")
            if nii.name.endswith(".nii.gz")
            else nii.with_suffix(".json")
        )
        acq_time = "n/a"
        if json_path.exists():
            try:
                meta = json.loads(json_path.read_text())
                key = time_of_day(str(meta.get("AcquisitionTime", "")))
                if key in time_to_acqtime:
                    acq_time = time_to_acqtime[key]
            except (OSError, ValueError):
                pass
        rows.append((rel, acq_time))

    # 4. Sort by acq_time (acquisition order); unmatched ('n/a') last.
    rows.sort(key=lambda r: (r[1] == "n/a", r[1], r[0]))

    # 5. Overwrite the scans.tsv.
    out = ["filename\tacq_time"] + [f"{fn}\t{at}" for fn, at in rows]
    path.write_text("\n".join(out) + "\n")

    logger.info(f"regenerate_scans_tsv: wrote {len(rows)} rows to {path.name}")
    return True


def _find_bids_root(path: Path) -> Path | None:
    """Find the BIDS dataset root from a path inside the dataset.

    Traverses parent directories until a ``sub-*`` directory is found,
    then returns its parent (the BIDS root).  Returns ``None`` when no
    such parent can be located.
    """
    for parent in path.parents:
        if parent.name.startswith("sub-"):
            return parent.parent
    return None


@register_fix("intended_for")
def fix_intended_for(path: Path, spec: dict) -> bool:
    """Populate IntendedFor in a fieldmap JSON with paths to matching NIfTI files.

    Searches for NIfTI files matching ``target_pattern`` within the same
    session directory as the fieldmap JSON and sets the ``IntendedFor``
    field.  By default paths are written relative to the subject directory
    (e.g. ``"ses-pre/func/sub-01_ses-pre_task-rest_bold.nii.gz"``), which is
    the format expected by most BIDS apps (including fMRIPrep).  Set
    ``use_bids_uri: true`` in the spec to use the ``bids::`` URI format
    instead.

    Spec fields
    -----------
    target_pattern : str
        Glob pattern for target NIfTI files, relative to the session
        directory (e.g. ``"func/*bold.nii.gz"``).
    use_bids_uri : bool, optional
        When ``true``, write paths using the ``bids::`` URI scheme
        (e.g. ``"bids::sub-01/ses-pre/func/sub-01_ses-pre_task-rest_bold.nii.gz"``).
        Defaults to ``false``.
    """
    if path.suffix != ".json":
        return False

    target_pattern = spec.get("target_pattern", "")
    if not target_pattern:
        logger.warning(f"intended_for fix: no target_pattern specified for {path}")
        return False

    use_bids_uri = bool(spec.get("use_bids_uri", False))

    # The session directory is the parent of the modality folder (e.g. fmap/).
    session_dir = path.parent.parent

    if use_bids_uri:
        bids_root = _find_bids_root(path)
        if bids_root is None:
            logger.warning(
                f"intended_for fix: could not determine BIDS root for {path}"
            )
            return False

    # Collect target NIfTI files within the session directory.
    target_paths = sorted(session_dir.glob(target_pattern))

    if not target_paths:
        logger.warning(
            f"intended_for fix: no targets matching '{target_pattern}' in {session_dir}"
        )
        return False

    if use_bids_uri:
        intended_for = [
            f"bids::{p.relative_to(bids_root).as_posix()}" for p in target_paths
        ]
    else:
        # Paths relative to the subject directory (fMRIPrep-compatible format),
        # e.g. "ses-pre/func/sub-01_ses-pre_task-rest_bold.nii.gz".
        subject_dir = session_dir.parent
        intended_for = [p.relative_to(subject_dir).as_posix() for p in target_paths]

    with open(path) as f:
        data = json.load(f)
    data["IntendedFor"] = intended_for
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
        f.write("\n")
    return True


def _axcodes2aff(axcodes, scale, translate, labels=None):
    """Create a homogeneous affine from axis codes.

    Uses the provided scale and translate to set diag and offset.

    Parameters
    ----------
    axcodes : sequence of length p
        Axis codes, e.g. ('R','A','S') or (None, 'L', 'S').
    scale: (3,) list of scaling values for X Y Z
    translate: (3,) list of translation values for X Y Z
    labels : sequence of (2,) label tuples, optional
        Same semantics as for axcodes2ornt / ornt2axcodes.  If None, defaults
        to (('L','R'), ('P','A'), ('I','S')).

    Returns
    -------
    aff : (p+1, p+1) ndarray
        Homogeneous affine implementing the permutation and flips implied by
        `axcodes`, with provided translation and scaling.

    Notes
    -----
    - If an axis code is None (a dropped axis), the corresponding column in
      the linear part is left all zeros.
    """
    from nibabel.orientations import axcodes2ornt

    ornt = axcodes2ornt(axcodes, labels)
    p = ornt.shape[0]
    aff = np.zeros((p + 1, p + 1), dtype=float)
    # Fill linear part: for each input axis (column), put a 1 or -1 in the
    # output-axis row indicated by ornt[:,0]
    for in_idx, (out_ax, flip) in enumerate(ornt):
        if np.isnan(out_ax):
            # dropped axis -> leave column zero
            continue
        out_idx = int(out_ax)
        aff[out_idx, in_idx] = float(flip) * scale[in_idx]
        aff[out_idx, p] = translate[in_idx]
    aff[p, p] = 1.0
    return aff


@register_fix("fix_orientation_quadruped")
def fix_orientation_quadruped(path: Path, spec: dict) -> bool:
    """Robust and minimal reorientation of quadruped (sphinx) data."""
    if not any(path.name.endswith(ext) for ext in [".nii", ".nii.gz"]):
        return False

    img = nib.load(path)
    scale = img.header.get_zooms()
    old_affine = img.affine

    # quadruped orientation requires reorder ([0,2,1]) then flip ([1,-1,1])
    quad_ornt = np.array([[0, 2, 1], [1, -1, 1]]).T  #  (e.g. RPI to RSP)

    # apply these transformations to the original orientation
    init_orient = nib.orientations.aff2axcodes(old_affine)

    out_orient_reordered = [init_orient[i] for i in quad_ornt[:, 0]]

    out_orient_flipped = []
    flip_lut = dict(zip("RASLPI", "LPIRAS", strict=False))
    for ax, flip in zip(out_orient_reordered, quad_ornt[:, 1], strict=False):
        if flip == 1:
            out_orient_flipped.append(ax)
        else:
            out_orient_flipped.append(flip_lut[ax])

    out_orient = "".join(out_orient_flipped)

    # get the voxel coordinates of origin (magnet isocentre)
    # using original affine (we want to ensure these same voxel
    # coordinates also get mapped to the magnet isocentre

    origin_ras = np.zeros((4, 1))
    origin_ras[-1, 0] = 1
    origin_old_vox = np.linalg.inv(old_affine) @ origin_ras

    # make an initial affine with zero translation offset
    # (will add the offset later based on magnet isocentre)
    affine = _axcodes2aff(out_orient, scale=scale, translate=np.zeros((3, 1)))

    offset = affine @ origin_old_vox

    # adjust offset to obtain phys origin (ie scanner isocenter) in identical vox location
    affine[:, -1] = -offset[:, 0]

    out_img = nib.Nifti1Image(img.dataobj, affine=affine, header=img.header)
    out_img.to_filename(path)
    return True


def _compute_nifti_hash(path: Path) -> str:
    """Compute hash of NIfTI file data for duplicate detection.

    Loads the NIfTI data and computes MD5 hash of the array data.
    This is more reliable than file-level hashing as it ignores
    minor header differences.

    Note: For very large files, this may be memory-intensive as it
    loads the entire image into memory.
    """
    img = nib.load(path)
    data = np.asanyarray(img.dataobj)
    return hashlib.md5(data.tobytes()).hexdigest()


@register_fix("remove_duplicate_niftis", grouped=True)
def remove_duplicate_niftis(paths: list[Path], spec: dict) -> int:
    """Remove duplicate NIfTI files keeping the first one (alphanum sorted)."""

    # Sort files alphanumerically
    nifti_files = sorted(paths, key=str)

    # Group files by their content hash
    hash_to_files = {}
    for nifti_file in nifti_files:
        try:
            file_hash = _compute_nifti_hash(nifti_file)
            if file_hash not in hash_to_files:
                hash_to_files[file_hash] = []
            hash_to_files[file_hash].append(nifti_file)
        except (OSError, ValueError, nib.spatialimages.ImageFileError) as e:
            # If we can't read a file, skip it
            logger.warning(f"Could not compute hash for {nifti_file}: {e}")
            continue

    # Remove duplicates (keep first, remove rest)
    files_removed = 0
    for _file_hash, files in hash_to_files.items():
        if len(files) > 1:
            # Keep the first file (already sorted), remove the rest
            for duplicate_file in files[1:]:
                # Remove the NIfTI file
                duplicate_file.unlink()
                files_removed += 1

                # Remove corresponding JSON sidecar if it exists
                # Handle both .nii and .nii.gz extensions
                if duplicate_file.suffix == ".gz" and str(duplicate_file).endswith(
                    ".nii.gz"
                ):
                    # For .nii.gz, replace with .json
                    json_file = duplicate_file.with_suffix("").with_suffix(".json")
                elif duplicate_file.suffix == ".nii":
                    # For .nii, replace with .json
                    json_file = duplicate_file.with_suffix(".json")
                else:
                    # Unknown extension, skip
                    continue

                if json_file.exists():
                    json_file.unlink()
                    files_removed += 1

    return files_removed


@register_fix("split_multiecho_nifti")
def split_multiecho_nifti(path: Path, spec: dict) -> bool:
    """Split a multi-echo NIfTI into separate echo volumes and an average echo image.

    Expects a 4D NIfTI where the 4th dimension indexes echoes.  Produces one
    3D file per echo (``echo-N`` entity placed after ``run-``) and one average
    echo image (``rec-avgecho`` entity placed before ``run-``), then removes
    the original combined file.  JSON sidecars are copied for every output
    file and the original sidecar is removed alongside the NIfTI.
    """
    if not any(path.name.endswith(ext) for ext in [".nii", ".nii.gz"]):
        return False

    img = nib.load(path)

    # Use img.shape to check dimensions before loading full data array
    if len(img.shape) != 4 or img.shape[3] < 2:
        return False

    data = np.asanyarray(img.dataobj)
    n_echoes = data.shape[3]

    # Parse filename base and extension
    if path.name.endswith(".nii.gz"):
        ext = ".nii.gz"
        base = path.name[:-7]
    else:
        ext = ".nii"
        base = path.name[:-4]

    # Locate the run entity so we can place echo- / rec- correctly
    run_match = re.search(r"(_run-[^_]+)", base)

    # JSON sidecar path (same stem, .json extension)
    json_path = (
        path.with_suffix("").with_suffix(".json")
        if ext == ".nii.gz"
        else path.with_suffix(".json")
    )

    # Save individual echo volumes
    for echo_idx in range(n_echoes):
        echo_num = echo_idx + 1
        echo_data = data[..., echo_idx]
        echo_img = nib.Nifti1Image(echo_data, img.affine, img.header)

        # echo- placed immediately after run- (BIDS spec)
        if run_match:
            echo_base = (
                base[: run_match.end()] + f"_echo-{echo_num}" + base[run_match.end() :]
            )
        else:
            last_us = base.rfind("_")
            if last_us >= 0:
                echo_base = base[:last_us] + f"_echo-{echo_num}" + base[last_us:]
            else:
                echo_base = base + f"_echo-{echo_num}"

        nib.save(echo_img, path.parent / (echo_base + ext))

        if json_path.exists():
            shutil.copy2(json_path, path.parent / (echo_base + ".json"))

    # Create average echo image (float32) with rec-avgecho entity
    avg_data = np.mean(data, axis=3).astype(np.float32)
    avg_img = nib.Nifti1Image(avg_data, img.affine, img.header)
    avg_img.set_data_dtype(np.float32)

    # rec- placed immediately before run- (BIDS spec)
    if run_match:
        avg_base = (
            base[: run_match.start()] + "_rec-avgecho" + base[run_match.start() :]
        )
    else:
        last_us = base.rfind("_")
        if last_us >= 0:
            avg_base = base[:last_us] + "_rec-avgecho" + base[last_us:]
        else:
            avg_base = base + "_rec-avgecho"

    nib.save(avg_img, path.parent / (avg_base + ext))

    if json_path.exists():
        shutil.copy2(json_path, path.parent / (avg_base + ".json"))

    # Remove the original multi-echo file and its JSON sidecar
    path.unlink()
    if json_path.exists():
        json_path.unlink()

    return True


def _select_volumes(img, index):
    """Volumes ``index`` (an int or slice) of a 4D image, as stored.

    Keeps the stored values and their scaling (scl_slope / scl_inter), so the
    output holds exactly the input's data; slicing the scaled data instead
    would rescale and requantize integer data on save.
    """
    if not hasattr(img.dataobj, "get_unscaled"):
        return img.slicer[..., index]
    out = type(img)(img.dataobj.get_unscaled()[..., index], img.affine, img.header)
    out.header.set_slope_inter(img.dataobj.slope, img.dataobj.inter)
    return out


@register_fix("split_volumes")
def split_volumes(path: Path, spec: dict) -> bool:
    """Split a 4D NIfTI into one file per volume, named and described per volume.

    ``volumes`` lists the output files in volume order, one per volume of the
    input. Each item has ``suffix``: entities and suffix that replace the
    input's suffix (e.g. ``mt-off_MTS`` turns ``..._flip-1_MTw`` into
    ``..._flip-1_mt-off_MTS``; entities are put in BIDS order), and optionally
    ``json``: fields set in that volume's sidecar. Sidecar fields listed in
    ``per_volume_keys`` hold one value per volume (as written by the metadata
    stage); each output gets its own value. VolumeLoopOrder / VolumeLoopSizes
    are removed, as each output holds a single volume.

    With ``loop`` (a label in the sidecar's VolumeLoopOrder, e.g. ``SATTRANS``),
    the input is split along that volume loop only: ``volumes`` lists one output
    per value of the loop, and each output keeps the other loops (e.g. COIL,
    for coil combination in the recon stage), with VolumeLoopOrder /
    VolumeLoopSizes updated to match. ``per_volume_keys`` then hold one value
    per value of the loop.

    Raises when the number of volumes (or loop values) does not match
    ``volumes``, when the input has side files other than its sidecar, or when
    an output exists.
    """
    if path.name.endswith(".nii.gz"):
        ext = ".nii.gz"
    elif path.suffix == ".nii":
        ext = ".nii"
    else:
        return False
    volumes = spec.get("volumes") or []
    stem = path.name[: -len(ext)]
    parsed = utils.parse_stem(stem)
    if parsed is None:
        raise ValueError(f"split_volumes: {path.name} is not a BIDS file name")
    entities, _ = parsed

    img = nib.load(path)
    n_vols = img.shape[3] if len(img.shape) == 4 else 1

    json_path = path.parent / f"{stem}.json"
    others = [p for p in path.parent.glob(f"{stem}.*") if p not in (path, json_path)]
    if others:
        raise ValueError(
            f"split_volumes: {path.name} has side files that would be left "
            f"behind: {sorted(p.name for p in others)}"
        )
    sidecar = json.loads(json_path.read_text()) if json_path.exists() else None

    # Volumes of each output (as a slice of the input's 4th dimension), and the
    # volume loops each output keeps
    loop = spec.get("loop")
    kept_order, kept_sizes = [], []
    if loop is None:
        n_out = n_vols
        out_slices = list(range(n_vols))
    else:
        order = (sidecar or {}).get("VolumeLoopOrder") or []
        sizes = (sidecar or {}).get("VolumeLoopSizes") or []
        if loop not in order or len(order) != len(sizes):
            raise ValueError(
                f"split_volumes: loop {loop!r} is not in the VolumeLoopOrder of "
                f"{path.name} ({order})"
            )
        if math.prod(sizes) != n_vols:
            raise ValueError(
                f"split_volumes: VolumeLoopSizes {sizes} of {path.name} do not "
                f"match its {n_vols} volume(s)"
            )
        j = order.index(loop)
        n_out = sizes[j]
        outer = math.prod(sizes[:j])
        inner = math.prod(sizes[j + 1 :])
        # Loops are outer -> inner: each value of the outermost loop is a block
        # of volumes, of the innermost loop every n-th volume
        if outer == 1:
            out_slices = [slice(i * inner, (i + 1) * inner) for i in range(n_out)]
        elif inner == 1:
            out_slices = [slice(i, n_vols, n_out) for i in range(n_out)]
        else:
            raise ValueError(
                f"split_volumes: splitting {path.name} along the middle loop "
                f"{loop!r} of {order} is not supported"
            )
        kept_order = order[:j] + order[j + 1 :]
        kept_sizes = sizes[:j] + sizes[j + 1 :]
        if math.prod(kept_sizes) == 1:
            out_slices = [s.start for s in out_slices]
            kept_order, kept_sizes = [], []
    if n_out != len(volumes):
        what = "volume(s)" if loop is None else f"value(s) of loop {loop}"
        raise ValueError(
            f"split_volumes: {path.name} has {n_out} {what}, but "
            f"{len(volumes)} are listed in 'volumes'"
        )

    per_volume = {}
    for key in spec.get("per_volume_keys", []):
        if sidecar is None or key not in sidecar:
            logger.warning(f"split_volumes: {key} not in the sidecar of {path.name}")
            continue
        values = sidecar[key]
        if not isinstance(values, list) or len(values) != n_out:
            raise ValueError(
                f"split_volumes: {key} of {path.name} is {values!r}, not one "
                f"value per output ({n_out})"
            )
        per_volume[key] = values

    # Output names
    out_stems = []
    for vol in volumes:
        new = utils.parse_stem(f"x-x_{vol['suffix']}")
        if new is None:
            raise ValueError(f"split_volumes: invalid suffix {vol['suffix']!r}")
        new_entities, new_suffix = new
        out = entities
        for key, label in new_entities[1:]:
            if key not in utils.BIDS_ENTITY_ORDER:
                raise ValueError(f"split_volumes: unknown BIDS entity {key!r}")
            out = utils.set_entity(out, key, label)
        out_stems.append(utils.build_stem(out, new_suffix))
    if len(set(out_stems)) != len(out_stems):
        raise ValueError(f"split_volumes: output names are not unique: {out_stems}")
    existing = [s for s in out_stems if (path.parent / f"{s}{ext}").exists()]
    if existing:
        raise ValueError(f"split_volumes: outputs already exist: {existing}")

    for i, (vol, out_stem) in enumerate(zip(volumes, out_stems, strict=True)):
        nib.save(_select_volumes(img, out_slices[i]), path.parent / f"{out_stem}{ext}")
        if sidecar is not None:
            out_json = {
                k: v
                for k, v in sidecar.items()
                if k not in ("VolumeLoopOrder", "VolumeLoopSizes")
            }
            if kept_order:
                out_json["VolumeLoopOrder"] = kept_order
                out_json["VolumeLoopSizes"] = kept_sizes
            out_json.update({k: v[i] for k, v in per_volume.items()})
            out_json.update(vol.get("json", {}))
            with open(path.parent / f"{out_stem}.json", "w") as f:
                json.dump(out_json, f, indent=2)
                f.write("\n")
        what = "volume" if loop is None else f"{loop}"
        logger.info(f"split_volumes: {path.name} {what} {i} → {out_stem}{ext}")

    path.unlink()
    json_path.unlink(missing_ok=True)
    return True


def _mp2rage_robust_func(inv1: np.ndarray, inv2: np.ndarray, beta: float) -> np.ndarray:
    """Robust MP2RAGE combination function.

    Adapted from Jose Marques' RobustCombination MATLAB implementation,
    https://github.com/JosePMarques/MP2RAGE-related-scripts, as described in
    Caan et al. (2019) https://doi.org/10.1371/journal.pone.0099676.
    """
    return (np.conj(inv1) * inv2 - beta) / (inv1**2 + inv2**2 + 2 * beta)


def _rootsquares_pos(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Positive root of ax^2 + bx + c = 0.

    Uses the equivalent form 2c / (-b - sqrt(b^2 - 4ac)) rather than
    (-b + sqrt(b^2 - 4ac)) / 2a, which is 0/0 when a == 0 (UNI exactly at
    mid-range) and suffers catastrophic cancellation when a is small.
    Falls back to the standard form where the denominator vanishes (b == 0,
    e.g. zero-padded background).
    """
    sqrt_disc = np.sqrt(b**2 - 4 * a * c)
    denom = -b - sqrt_disc
    return np.where(denom != 0, (2 * c) / denom, (-b + sqrt_disc) / (2 * a))


def _rootsquares_neg(a: np.ndarray, b: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Negative root of ax^2 + bx + c = 0."""
    return (-b - np.sqrt(b**2 - 4 * a * c)) / (2 * a)


def _compute_mp2rage_uni_den(
    uni_path: Path,
    inv1_path: Path,
    inv2_path: Path,
    output_path: Path,
    multiplying_factor: int = 6,
) -> None:
    """Compute and save the noise-robust MP2RAGE UNI-DEN image.

    Implements the algorithm from Caan et al. (2019):
    https://doi.org/10.1371/journal.pone.0099676

    Parameters
    ----------
    uni_path:
        Path to the MP2RAGE UNI NIfTI file.
    inv1_path:
        Path to the INV1 (first inversion) NIfTI file.
    inv2_path:
        Path to the INV2 (second inversion) NIfTI file.
    output_path:
        Destination path for the UNI-DEN output NIfTI file.
    multiplying_factor:
        Noise scaling factor.  Values between 1 and 10 are typical; higher
        values suppress more noise.  Defaults to ``6``.
    """
    mp2rage_img = nib.load(uni_path)
    inv1_img = nib.load(inv1_path)
    inv2_img = nib.load(inv2_path)

    mp2rage_data = mp2rage_img.get_fdata()
    inv1_data = inv1_img.get_fdata()
    inv2_data = inv2_img.get_fdata()

    with np.errstate(all="ignore"):
        if mp2rage_data.min() >= 0 and mp2rage_data.max() >= 0.51:
            # Convert from positive integer format to -0.5 to 0.5 range
            mp2rage_data = (mp2rage_data - mp2rage_data.max() / 2) / mp2rage_data.max()
            integer_format = True
        else:
            integer_format = False

        # Give the correct polarity to INV1
        inv1_data = np.sign(mp2rage_data) * inv1_data

        # Estimate a phase-sensitive INV1 using INV2 as reference
        inv1_pos = _rootsquares_pos(
            -mp2rage_data, inv2_data, -(inv2_data**2) * mp2rage_data
        )
        inv1_neg = _rootsquares_neg(
            -mp2rage_data, inv2_data, -(inv2_data**2) * mp2rage_data
        )

        inv1_final = inv1_data.copy()
        mask_neg = np.abs(inv1_data - inv1_pos) > np.abs(inv1_data - inv1_neg)
        inv1_final[mask_neg] = inv1_neg[mask_neg]
        inv1_final[~mask_neg] = inv1_pos[~mask_neg]

        # Estimate noise from the corner of INV2 and compute robust combination
        noise_level = multiplying_factor * np.mean(inv2_data[:, -11:, -11:])
        result = _mp2rage_robust_func(inv1_final, inv2_data, noise_level**2)

        if integer_format:
            result = np.round(4095 * (result + 0.5))

    result_int16 = nib.casting.float_to_int(result, "int16")
    new_img = nib.Nifti1Image(result_int16, mp2rage_img.affine, mp2rage_img.header)
    new_img.set_data_dtype(np.int16)
    nib.save(new_img, output_path)


@register_fix("gen_mp2rage_uni_den")
def gen_mp2rage_uni_den(path: Path, spec: dict) -> bool:
    """Generate a noise-robust MP2RAGE UNI-DEN T1w image from UNI, INV1, and INV2.

    For a ``_UNIT1`` MP2RAGE NIfTI file this fix locates the matching INV1 and
    INV2 inversion images in the same directory and computes a denoised T1w
    image (UNI-DEN) using the robust combination method described in Caan et
    al. (2019).  The output is written as a T1w NIfTI with the ``acq-`` entity
    set to ``output_acq`` (default ``MP2RAGEpostproc``).

    Expected filename patterns (from cfmm_base heuristic):

    * UNI:   ``{prefix}_acq-MP2RAGE_{entities}_UNIT1.nii.gz``
    * INV1:  ``{prefix}_{entities}_inv-1_MP2RAGE.nii.gz``
    * INV2:  ``{prefix}_{entities}_inv-2_MP2RAGE.nii.gz``

    The fix is skipped when the destination file already exists *or* when a
    T1w file with ``acq-MP2RAGE`` (i.e. a scanner-produced T1w) is already
    present for the same subject/session/run.

    The JSON sidecar from the UNI file is copied to the new T1w output when
    present.

    Spec fields
    -----------
    multiplying_factor : int, optional
        Noise scaling factor passed to the UNI-DEN algorithm.  Increase up to
        ``10`` for more aggressive noise suppression.  Defaults to ``6``.
    output_acq : str, optional
        Value for the ``acq-`` BIDS entity in the output filename.  Defaults
        to ``"MP2RAGEpostproc"``.
    """
    if not any(path.name.endswith(ext) for ext in [".nii", ".nii.gz"]):
        return False

    multiplying_factor = int(spec.get("multiplying_factor", 6))
    output_acq = spec.get("output_acq", "MP2RAGEpostproc")

    # Parse filename: determine extension and base stem
    if path.name.endswith(".nii.gz"):
        ext = ".nii.gz"
        base = path.name[:-7]
    else:
        ext = ".nii"
        base = path.name[:-4]

    # Must end with _UNIT1 (BIDS MP2RAGE UNI suffix)
    unit1_marker = "_UNIT1"
    if not base.endswith(unit1_marker):
        logger.warning(f"gen_mp2rage_uni_den: '_UNIT1' suffix not found in {path.name}")
        return False

    base_stripped = base[: -len(unit1_marker)]

    # Must contain _acq-MP2RAGE_ to locate the split point
    acq_marker = "_acq-MP2RAGE_"
    idx = base_stripped.find(acq_marker)
    if idx == -1:
        logger.warning(f"gen_mp2rage_uni_den: '_acq-MP2RAGE_' not found in {path.name}")
        return False

    # Everything before the acq entity (subject/session prefix)
    before_acq = base_stripped[:idx]
    # Remaining entities after acq-MP2RAGE (e.g. run-01 or rec-DIS3D_run-01)
    other_entities = base_stripped[idx + len(acq_marker) :]

    anat_dir = path.parent

    # INV files share the same prefix and entities but have no acq- entity
    inv1_path = anat_dir / f"{before_acq}_{other_entities}_inv-1_MP2RAGE{ext}"
    inv2_path = anat_dir / f"{before_acq}_{other_entities}_inv-2_MP2RAGE{ext}"
    existing_t1w_path = anat_dir / f"{before_acq}_acq-MP2RAGE_{other_entities}_T1w{ext}"
    new_t1w_path = anat_dir / f"{before_acq}_acq-{output_acq}_{other_entities}_T1w{ext}"

    if not inv1_path.exists():
        logger.warning(f"gen_mp2rage_uni_den: INV1 not found: {inv1_path}")
        return False

    if not inv2_path.exists():
        logger.warning(f"gen_mp2rage_uni_den: INV2 not found: {inv2_path}")
        return False

    if existing_t1w_path.exists():
        logger.info(
            f"gen_mp2rage_uni_den: scanner T1w already exists, skipping: "
            f"{existing_t1w_path.name}"
        )
        return False

    if new_t1w_path.exists():
        logger.info(
            f"gen_mp2rage_uni_den: output already exists, skipping: {new_t1w_path.name}"
        )
        return False

    _compute_mp2rage_uni_den(
        path, inv1_path, inv2_path, new_t1w_path, multiplying_factor
    )

    # Copy JSON sidecar from UNI file
    uni_json = (
        path.with_suffix("").with_suffix(".json")
        if ext == ".nii.gz"
        else path.with_suffix(".json")
    )
    if uni_json.exists():
        new_t1w_json = (
            new_t1w_path.with_suffix("").with_suffix(".json")
            if ext == ".nii.gz"
            else new_t1w_path.with_suffix(".json")
        )
        shutil.copy2(uni_json, new_t1w_json)

    logger.info(f"gen_mp2rage_uni_den: generated {new_t1w_path.name}")
    return True


def describe_available_fixes():
    """Return a markdown list of all registered fixes and their docstrings."""
    lines = ["### Available Fixes:"]
    for name, meta in FIX_REGISTRY.items():
        func = meta["func"]
        doc = (func.__doc__ or "").strip().split("\n")[0]
        lines.append(f"- **{name}** — {doc}")
    return "\n".join(lines)
