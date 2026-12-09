import logging
import sys
from pathlib import Path


def extract_subject_session_from_path(file_path):
    """
    Extract subject and session IDs from a file path.

    Expects path components like 'sub-{subject}' and 'ses-{session}' in directory names.
    Ignores the filename to avoid extracting from filenames that contain sub-/ses- patterns.

    Args:
        file_path: Path to the file

    Returns:
        tuple: (subject, session) or (None, None) if not found
    """
    path_obj = Path(file_path)
    # Use only directory parts, not the filename
    parts = path_obj.parent.parts if path_obj.parent else []
    subject = None
    session = None
    for part in parts:
        if part.startswith("sub-") and not subject:
            # Only extract if we haven't found one yet (take the first occurrence)
            subject = part.replace("sub-", "")
        elif part.startswith("ses-") and not session:
            # Only extract if we haven't found one yet (take the first occurrence)
            session = part.replace("ses-", "")
    return subject, session


def setup_logger(log_file=None):
    logger = logging.getLogger(__name__)
    logger.setLevel(logging.INFO)

    formatter = logging.Formatter("%(asctime)s - %(levelname)s - %(message)s")

    if log_file:
        handler = logging.FileHandler(log_file)
    else:
        handler = logging.StreamHandler(sys.stderr)

    handler.setFormatter(formatter)

    # Attach handler to THIS logger
    logger.addHandler(handler)

    # ⭐ IMPORTANT: attach handler to the ROOT logger too
    root = logging.getLogger()
    root.setLevel(logging.INFO)
    root.addHandler(handler)

    if log_file:
        # Redirect stdout and stderr to the same log file
        sys.stdout = open(log_file, "a")
        sys.stderr = open(log_file, "a")

    return logger


def find_tar_files(dicoms_dir, prepdicom_dir=None) -> list[Path]:
    """
    The DICOM tar files of a session: those in dicoms_dir (download stage),
    each replaced by the tar of the same name in prepdicom_dir when the prepdicom stage
    wrote one (it only writes tar files it changed).
    """
    dicoms_dir = Path(dicoms_dir)
    tar_files = sorted(dicoms_dir.glob("*.tar")) or sorted(dicoms_dir.glob("*.tar.gz"))
    if prepdicom_dir is None:
        return tar_files
    return [
        Path(prepdicom_dir) / t.name if (Path(prepdicom_dir) / t.name).exists() else t
        for t in tar_files
    ]


# ── BIDS file names ──────────────────────────────────────────────────────────

# BIDS entity order (from the BIDS specification)
BIDS_ENTITY_ORDER = [
    "sub", "ses", "sample", "task", "tracksys", "acq", "nuc", "voi", "ce",
    "trc", "stain", "rec", "dir", "run", "mod", "echo", "flip", "inv", "mt",
    "part", "proc", "hemi", "space", "split", "recording", "chunk", "seg",
    "res", "den", "label", "desc",
]  # fmt: skip


def parse_stem(stem: str):
    """BIDS file stem -> ([(entity, label), ...], suffix), or None if it is not one."""
    *pairs, suffix = stem.split("_")
    if not pairs or "-" in suffix or any("-" not in p for p in pairs):
        return None
    return [tuple(p.split("-", 1)) for p in pairs], suffix


def build_stem(entities, suffix) -> str:
    return "_".join(f"{k}-{v}" for k, v in entities) + "_" + suffix


def set_entity(entities, key, label):
    """Set (or, with label None, remove) an entity, keeping BIDS order."""
    out = [(k, v) for k, v in entities if k != key]
    if label is None:
        return out
    rank = BIDS_ENTITY_ORDER.index(key)
    pos = next(
        (
            i
            for i, (k, _) in enumerate(out)
            if k in BIDS_ENTITY_ORDER and BIDS_ENTITY_ORDER.index(k) > rank
        ),
        len(out),
    )
    return out[:pos] + [(key, label)] + out[pos:]
