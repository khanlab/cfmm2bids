"""
Extract DICOM header information that dcm2niix does not write (metadata stage).

Each sidecar of a converted session is matched to its DICOM series by the
SeriesNumber that dcm2niix writes in the JSON, so nothing here depends on how
the heuristic names the files. Only Bruker enhanced MR DICOMs are handled for
now; sidecars from other DICOMs (e.g. Siemens) are left as they are.

For a Bruker enhanced series:

- every sidecar: volume loop structure (VolumeLoopOrder, VolumeLoopSizes,
  and NumberOfCoils when the coils are separate volumes) and, for series
  written by the prepdicom stage, where they came from (SourceSeriesNumber,
  DoubleSampleIndex, CycleIndex)
- *_dwi: .bval/.bvec, .bmat, and for dtiEpiFreeShapes .shapeperdir/.shp*/.freqs,
  repeated to one entry per volume when volumes hold more than the diffusion
  directions (e.g. coils)
- data with echoes stacked in the volumes (an ECHO loop): EchoTimes, NumberOfEchoes
- *_inv-<n>_*_MP2RAGE: the MP2RAGE fields of inversion n; *_MP2RAGE without
  inv (both inversions in one 4D file): InversionTime and FlipAngle per
  inversion, for the split_volumes fix
- *_TB1DREAM: StimulatedEchoFlipAngle, the flip angle of the STEAM
  preparation pulses (SteamPulse); FlipAngle (from dcm2niix) is the readout's

BIDSIGNORE lists the side files written here that are not BIDS.
"""

import json
import logging
import re
import tarfile
from pathlib import Path, PurePosixPath

import nibabel as nib
import numpy as np
import pydicom
from pydicom.filereader import read_partial

from lib.split_dicom import (
    PER_FRAME_TAG,
    PIXEL_DATA_TAG,
    SPLIT_CYCLE_ELEM,
    SPLIT_DOUBLE_SAMPLE_ELEM,
    SPLIT_PRIVATE_CREATOR,
    SPLIT_PRIVATE_GROUP,
    SPLIT_SOURCE_SERIES_ELEM,
)

logger = logging.getLogger(__name__)

ENHANCED_MR_STORAGE = "1.2.840.10008.5.1.4.1.1.4.1"
BRUKER_METHOD_TAG = (0x0177, 0x1100)
GAMMA_H = 42.577478518  # MHz/T

# Side files with one entry per volume (repeated / trimmed with the volumes)
PER_VOLUME_EXTS = ("bval", "bvec", "bmat", "shapeperdir", "freqs")
# Side files written here that are not part of BIDS
BIDSIGNORE = ["*.bmat", "*.shapeperdir", "*.shp*", "*.freqs"]


# ── Bruker method (JCAMP-DX) ─────────────────────────────────────────────────


def parse_method(lines: list) -> dict:
    """Parse a Bruker PV360 (JCAMP-DX) method file. Keys without '$'.
    Returns {key: [tokens]} for arrays or {key: 'string'}."""
    params = {}
    i = 0
    while i < len(lines):
        line = lines[i].strip()
        m = re.match(r"^##\$(\w+)=(.*)$", line)
        if not m:
            i += 1
            continue

        key = m.group(1)
        rest = m.group(2).strip()

        arr_m = re.match(r"^\(\s*([\d,\s]+)\)\s*(.*)", rest)
        if arr_m:
            dims = [int(d) for d in re.split(r"[\s,]+", arr_m.group(1).strip()) if d]
            total = int(np.prod(dims))

            tokens = arr_m.group(2).split() if arr_m.group(2).strip() else []
            j = i + 1
            while j < len(lines):
                next_line = lines[j].strip()
                if next_line.startswith("##"):
                    break
                tokens += next_line.split()
                j += 1
                if len(tokens) >= total:
                    break

            params[key] = tokens[:total]
            i = j
        else:
            params[key] = rest
            i += 1

    return params


def get_array(method: dict, key: str) -> list:
    """Numeric values of a method parameter, expanding JCAMP run-length tokens
    such as "@12*(0)". Tokens that are not numbers are dropped."""
    val = method.get(key)
    if val is None:
        return []
    tokens = val if isinstance(val, list) else [str(val).strip()]
    out = []
    for t in tokens:
        if t.startswith("@") and "*(" in t:
            values = [t[t.index("(") + 1 : -1]] * int(t[1 : t.index("*")])
        else:
            values = [t]
        for v in values:
            try:
                out.append(float(v))
            except ValueError:
                pass
    return out


def get_float(method: dict, key: str, default=None):
    v = get_array(method, key)
    return v[0] if v else default


def read_method(ds) -> dict | None:
    """Parsed Bruker method from the private tag of a DICOM header, or None."""
    elem = ds.get(BRUKER_METHOD_TAG)
    if elem is None or not getattr(elem, "value", None):
        return None
    raw = elem.value
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    return parse_method(text.splitlines())


# ── Finding the DICOM series of a sidecar ────────────────────────────────────


def _read_index_header(fp):
    """Header up to the per-frame sequence or pixel data (fast for any DICOM)."""
    return read_partial(
        fp, stop_when=lambda tag, vr, length: tag in (PER_FRAME_TAG, PIXEL_DATA_TAG)
    )


def is_bruker_enhanced(hdr) -> bool:
    return (
        "BRUKER" in str(hdr.get("Manufacturer", "")).upper()
        and str(hdr.get("SOPClassUID", "")) == ENHANCED_MR_STORAGE
    )


def index_bruker_series(tar_files, splits: list | None = None) -> dict:
    """
    {SeriesNumber: [(tar file, member name), ...]} for the Bruker enhanced
    DICOMs in tar_files. Folders (series) whose first file is not Bruker
    enhanced are skipped after reading that one header.

    When a list is given as splits, one record per series split by the prepdicom
    stage is appended to it: {"tar", "series_number", "component", and the
    split_info fields}.
    """
    index, seen = {}, set()
    for tar_file in tar_files:
        with tarfile.open(tar_file) as tf:
            folders = {}
            for m in tf.getmembers():
                if m.isfile() and m.name.lower().endswith(".dcm"):
                    folders.setdefault(str(PurePosixPath(m.name).parent), []).append(m)
            for members in folders.values():
                members.sort(key=lambda m: m.name)
                for i, m in enumerate(members):
                    hdr = _read_index_header(tf.extractfile(m))
                    if i == 0 and not is_bruker_enhanced(hdr):
                        break
                    sn = int(hdr.SeriesNumber)
                    # The split files of a series share its folder, so check
                    # the first file of each series number
                    if splits is not None and (tar_file, sn) not in seen:
                        seen.add((tar_file, sn))
                        info = split_info(hdr, sn)
                        if "DoubleSampleIndex" in info:
                            splits.append(
                                {
                                    "tar": Path(tar_file),
                                    "series_number": sn,
                                    "component": complex_component(hdr),
                                    **info,
                                }
                            )
                    index.setdefault(sn, []).append((Path(tar_file), m.name))
    return index


def read_series_headers(entries) -> list:
    """Full headers (without pixel data) of the files of one series."""
    headers = []
    for tar_file, name in entries:
        with tarfile.open(tar_file) as tf:
            headers.append(
                pydicom.dcmread(
                    tf.extractfile(name), stop_before_pixels=True, force=True
                )
            )
    return headers


# ── Volume loops and split info ──────────────────────────────────────────────


def volume_loops(headers) -> tuple[list, list, int] | None:
    """
    (loop labels outer → inner, loop sizes, number of TemporalPositionIndex
    values) from the DimensionIndexSequence of a series, or None without it.

    Loops are the dimensions with more than one value, except slices and
    COMPLEX (dcm2niix writes real/imaginary to separate files). dcm2niix orders
    volumes in DimensionIndexSequence order when TemporalPositionIndex is
    constant (unsplit data) or equals the volume number (split_dicom output).
    """
    labels = [
        str(d.get("DimensionDescriptionLabel", "")).upper()
        for d in headers[0].get("DimensionIndexSequence", [])
    ]
    contents = [
        f.FrameContentSequence[0]
        for h in headers
        for f in h.get("PerFrameFunctionalGroupsSequence", [])
    ]
    if not labels or not contents:
        return None
    # a single index value is read as an int
    divs = [
        [v] if isinstance(v := c.DimensionIndexValues, int) else list(v)
        for c in contents
    ]
    order, sizes = [], []
    for k, label in enumerate(labels):
        n = len({d[k] for d in divs})
        if n > 1 and label not in ("COMPLEX", "SLICE", "SLICE PACKAGE"):
            order.append(label)
            sizes.append(n)
    n_tpi = len({c.get("TemporalPositionIndex") for c in contents})
    return order, sizes, n_tpi


def complex_component(hdr) -> str:
    """REAL, IMAGINARY, MAGNITUDE or PHASE from ImageType ("" if none)."""
    image_type = [str(t).upper() for t in hdr.get("ImageType", [])]
    return next(
        (t for t in ("REAL", "IMAGINARY", "MAGNITUDE", "PHASE") if t in image_type), ""
    )


def check_double_samples(splits: list, entries: list) -> None:
    """
    Raise an error when only some of the double samples of a series were
    converted. The prepdicom stage splits each double sample into its own series;
    when the heuristic gives them all the same file name, each one overwrites
    the previous one (heudiconv runs with --overwrite), and only the last
    is left.
    """
    converted = {e["series_number"] for e in entries if e["status"] == "updated"}
    groups = {}
    for rec in splits:
        key = (rec["tar"], rec["SourceSeriesNumber"], rec["component"])
        groups.setdefault(key, []).append(rec)
    problems = []
    for (tar, source, component), recs in sorted(groups.items(), key=str):
        all_ds = sorted({r["DoubleSampleIndex"] for r in recs})
        have_ds = sorted(
            {r["DoubleSampleIndex"] for r in recs if r["series_number"] in converted}
        )
        if have_ds and have_ds != all_ds:
            files = sorted(
                e["file"]
                for e in entries
                if e["status"] == "updated"
                and e["series_number"] in {r["series_number"] for r in recs}
            )
            problems.append(
                f"series {source} ({component or 'no complex component'}, "
                f"{tar.name}): the DICOMs have DoubleSampleIndex {all_ds}, but "
                f"only {have_ds} were converted ({', '.join(files)})"
            )
    if problems:
        raise ValueError(
            "Double samples missing after conversion:\n  - "
            + "\n  - ".join(problems)
            + "\nEach double sample is converted as its own series. When the "
            "heuristic key gives them all the same file name, each one overwrites "
            "the previous one and only the last is left. Include {item} in the "
            "key's template so that each double sample gets its own file, as "
            "the run entity (e.g. '..._dir-PA_run-{item:01d}_part-real_dwi') or "
            "at the end of the acq label (e.g. '..._acq-<label>DS{item:01d}_...'). "
            "The recon stage removes it from the name of the combined file, and "
            "numbers true runs run-1, run-2, ..."
        )


def split_info(hdr, series_number: int) -> dict:
    """Source series (and split indices) recorded by the prepdicom stage."""
    info = {"SourceSeriesNumber": series_number}
    try:
        block = hdr.private_block(SPLIT_PRIVATE_GROUP, SPLIT_PRIVATE_CREATOR)
    except KeyError:
        return info
    for field, elem in (
        ("SourceSeriesNumber", SPLIT_SOURCE_SERIES_ELEM),
        ("DoubleSampleIndex", SPLIT_DOUBLE_SAMPLE_ELEM),
        ("CycleIndex", SPLIT_CYCLE_ELEM),
    ):
        if elem in block:
            info[field] = int(block[elem].value)
    return info


# ── DWI ──────────────────────────────────────────────────────────────────────


def bvec_bval_from_method(method: dict):
    """
    (bvec (3, n), bval (n,)) from PVM_DwEffBval / PVM_DwDir / PVM_DwBMat.

    The directions are the main eigenvectors (SVD) of the b-matrices, with the
    polarity of PVM_DwDir. Zero vectors are inserted for b0 volumes missing from
    PVM_DwDir (except for OGSE protocols with 55 b-values, where it has them).
    """
    bval = np.array(get_array(method, "PVM_DwEffBval"))
    bvec = np.reshape(get_array(method, "PVM_DwDir"), (-1, 3))
    bmat = np.reshape(get_array(method, "PVM_DwBMat"), (-1, 9))

    bvec_from_mat = np.zeros((len(bval), 3))
    for idx, row in enumerate(bmat):
        _, _, vh = np.linalg.svd(np.reshape(row, (3, 3)), full_matrices=True)
        bvec_from_mat[idx] = vh[0]

    if len(bval) > len(bvec) and len(bval) != 55:
        for _ in range(len(bval) - len(bvec)):
            bvec = np.insert(bvec, np.argsort(bval)[0], 0, axis=0)
    for idx, dir_n in enumerate(bvec):
        mind1 = np.argmax(np.abs(dir_n))
        mind2 = np.argmax(np.abs(bvec_from_mat[idx]))
        if np.sign(dir_n[mind1] * bvec_from_mat[idx][mind2]) < 0:
            bvec_from_mat[idx] = -bvec_from_mat[idx]

    return bvec_from_mat.T, bval


def write_bvec_bval(bvec, bval, prefix: str) -> list:
    Path(f"{prefix}.bvec").write_text(
        "".join(" ".join(f"{v:.6f}" for v in bvec[row]) + "\n" for row in range(3))
    )
    Path(f"{prefix}.bval").write_text(" ".join(f"{int(v)}" for v in bval) + "\n")
    return [".bvec", ".bval"]


def write_bmat(method: dict, prefix: str) -> list:
    """{prefix}.bmat: 9 rows (b-matrix elements) x n directions."""
    raw = get_array(method, "PVM_DwBMat")
    if not raw:
        return []
    bmat = np.asarray(raw, dtype=np.float32).reshape(-1, 9).T
    Path(f"{prefix}.bmat").write_text(
        "".join(" ".join(str(v) for v in row) + " \n" for row in bmat)
    )
    return [".bmat"]


def write_custom_dwi(method: dict, prefix: str) -> list:
    """dtiEpiFreeShapes sequence: {prefix}.shapeperdir, .shp{n} (one per
    gradient shape) and .freqs. Nothing for other sequences."""
    if not method.get("DwShapesOn") or int(method.get("DwNShapes", 0)) == 0:
        return []
    n_shapes = int(method["DwNShapes"])
    arrays = {
        key: get_array(method, key)
        for key in (
            "DwShapePerDir",
            "DwShapeDurs",
            "DwShapePoints",
            "DwShapeSeps",
            "DwGradShapeArray",
        )
    }
    written = []
    # Shapes per direction
    shape_per_dir = np.array(arrays["DwShapePerDir"], dtype=int) - 1
    Path(f"{prefix}.shapeperdir").write_text(
        " ".join(str(v) for v in shape_per_dir) + " \n"
    )
    written.append(".shapeperdir")
    # The actual shapes
    shape_dt = np.array(arrays["DwShapeDurs"]) / np.array(arrays["DwShapePoints"])
    shape_gaps = np.array(arrays["DwShapeSeps"]) - np.array(arrays["DwShapeDurs"])
    n_zeros_gap = np.round(shape_gaps // shape_dt).astype(int)
    # DwGradShapeArray axes: shape number, gradient shape point, then 6 elements:
    # gx, gy, gz before the 180 pulse, then gx, gy, gz after it
    shape_all = np.reshape(np.array(arrays["DwGradShapeArray"]), (n_shapes, -1, 6))
    cent_mean = np.zeros(n_shapes)
    for ns in range(n_shapes):
        # Unified shape to calculate q-spectra and centroids from
        shp_a = shape_all[ns, :, :].T
        shp_net = np.concat(
            (-shp_a[0:3, :], np.zeros((3, n_zeros_gap[ns])), shp_a[3:6, :]), axis=1
        )
        q = np.cumsum(shp_net, axis=1)
        # Centroids
        Q = np.fft.fft(q, axis=1)
        freq = np.fft.fftfreq(shp_net.shape[1], d=shape_dt[ns] / 1000)
        Q = Q[:, 0 : Q.shape[1] // 2]
        freq = freq[0 : Q.shape[1]]
        Q[0] = Q[0] / 2  # needed for accurate 1-sided fft
        Q = np.abs(Q) ** 2  # spectral power
        # Rank of the b-matrix
        bm = np.zeros((3, 3))
        for n0 in range(3):
            for n1 in range(n0 + 1):
                bm[n0, n1] = np.sum(q[n0, :] * q[n1, :])
                bm[n1, n0] = bm[n0, n1]
        eigenvals = np.abs(np.linalg.eigvals(bm))
        eigenvals = eigenvals / eigenvals.max()
        brank = round(sum(eigenvals), 2)
        # No nan warnings for a gradient with all zeros
        with np.errstate(invalid="ignore"):
            cents = np.sum(Q * freq[None, :], axis=1) / np.sum(Q, axis=1)
        cent_mean[ns] = np.nanmean(cents)
        lines = [
            f"# DWI Gradient Shape {ns}",
            "# the rows after this header correspond to:",
            "#  temporal spacing between points in ms",
            "#  dead time between gradient shapes before and after 180 RF pulse, in ms",
            "#  q-spectra centroids for each of gx, gy, gz, in Hz. Will be nan if g is all zeros",
            "#  rank of bmatrix",
            "#  gradient amplitudes for gx of pre 180 shape",
            "#  gradient amplitudes for gy of pre 180 shape",
            "#  gradient amplitudes for gz of pre 180 shape",
            "#  gradient amplitudes for gx of post 180 shape",
            "#  gradient amplitudes for gy of post 180 shape",
            "#  gradient amplitudes for gz of post 180 shape",
            "# Note that the gradient amplitudes are normalized to max of 1; actual "
            "magnitudes can be calculated with help from .bval table and .shapeperdir file",
            f"{shape_dt[ns]} ",
            f"{shape_gaps[ns]} ",
            " ".join(str(c) for c in cents) + " ",
            f"{brank} ",
            *(" ".join(str(v) for v in row) + " " for row in shp_a),
        ]
        Path(f"{prefix}.shp{ns}").write_text("\n".join(lines) + "\n")
        written.append(f".shp{ns}")
    # Frequencies of all directions
    Path(f"{prefix}.freqs").write_text(
        " ".join(f"{cent_mean[v]:.2f}" for v in shape_per_dir) + " \n"
    )
    written.append(".freqs")
    return written


def repeat_per_volume(prefix: str, n_vols: int) -> list:
    """
    Repeat each row of the per-direction side files to one entry per volume,
    when the volumes hold more than the diffusion directions (e.g. coils and
    cycles, with the directions as the inner loop). Returns warnings.
    """
    warnings = []
    for ext in PER_VOLUME_EXTS:
        path = Path(f"{prefix}.{ext}")
        if not path.exists():
            continue
        rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
        n_dirs = len(rows[0])
        if n_dirs == n_vols:
            continue
        if n_vols % n_dirs:
            warnings.append(
                f"{n_vols} volumes is not a multiple of the {n_dirs} entries "
                f"in {path.name}; not repeated"
            )
            continue
        path.write_text(
            "".join(" ".join(row * (n_vols // n_dirs)) + " \n" for row in rows)
        )
    return warnings


# ── MP2RAGE ──────────────────────────────────────────────────────────────────


def mp2rage_fields(method: dict, inv_index: int | None) -> tuple[dict, list]:
    """
    BIDS MP2RAGE fields of inversion inv_index (1-based), and missing ones.
    With inv_index None (both inversions in one 4D file), InversionTime and
    FlipAngle hold one value per inversion, for the split_volumes fix.
    """
    frq = get_float(method, "PVM_FrqRef")
    tr_ms = get_float(method, "PVM_RepetitionTime")
    tre_ms = get_float(method, "EchoRepTime")
    tis = [round(v / 1e3, 6) for v in get_array(method, "MPRAGE_InversionTime")]
    fas = get_array(method, "MPRAGE_FlipAngle")
    matrix = get_array(method, "PVM_Matrix")
    overscans = get_array(method, "PVM_EncPftOverscans")
    if len(matrix) >= 3:
        number_shots = int(matrix[2])
    elif len(overscans) >= 3:
        number_shots = int(overscans[2]) * 2  # approximation
    else:
        number_shots = None

    if inv_index is None:
        inv_time, flip = tis or None, fas or None
    else:
        i = inv_index - 1
        inv_time = tis[i] if len(tis) > i else None
        flip = fas[i] if len(fas) > i else None
    values = {
        "MagneticFieldStrength": round(frq / GAMMA_H, 4) if frq else None,
        "RepetitionTimePreparation": round(tr_ms / 1e3, 6) if tr_ms else None,
        "RepetitionTimeExcitation": round(tre_ms / 1e3, 6) if tre_ms else None,
        "NumberShots": number_shots,
        "InversionTime": inv_time,
        "FlipAngle": flip,
    }
    fields = {k: v for k, v in values.items() if v is not None}
    return fields, [k for k, v in values.items() if v is None]


def pulse_flip_angle(method: dict, key: str) -> float | None:
    """Flip angle of a Bruker pulse struct parameter, e.g. SteamPulse =
    (length, bandwidth, flip angle, ...), or None when missing."""
    fields = str(method.get(key, "")).strip().lstrip("(").split(",")
    try:
        return float(fields[2])
    except (IndexError, ValueError):
        return None


# ── One session ──────────────────────────────────────────────────────────────


def _n_volumes(nii: Path) -> int:
    shape = nib.load(nii).shape
    return shape[3] if len(shape) > 3 else 1


def add_series_metadata(json_path: Path, headers: list, series_number: int) -> dict:
    """
    Add the metadata of one Bruker enhanced series to one of its sidecars (and
    write its side files). Returns a QC entry: fields / files written,
    warnings and notes (expected, harmless mismatches).
    """
    prefix = str(json_path)[: -len(".json")]
    nii = Path(f"{prefix}.nii.gz")
    suffix = json_path.name[: -len(".json")].rsplit("_", 1)[-1]
    entry = {"fields": [], "files": [], "warnings": [], "notes": []}
    warn = entry["warnings"].append
    sidecar = json.loads(json_path.read_text())
    updates = split_info(headers[0], series_number)
    method = read_method(headers[0])
    if method is None:
        warn("Bruker method missing from the DICOM header")
    n_vols = _n_volumes(nii) if nii.exists() else None

    # Volume loops
    loops = volume_loops(headers)
    order, sizes = [], []
    if loops is None:
        warn("no DimensionIndexSequence / per-frame info; volume loops not written")
    elif n_vols is None:
        warn(f"{nii.name} not found; volume loops not written")
    else:
        order, sizes, n_tpi = loops
        if int(np.prod(sizes)) != n_vols or n_tpi not in (1, n_vols):
            msg = (
                f"loops {order} {sizes} (TemporalPositionIndex values: {n_tpi}) "
                f"do not match the {n_vols} volumes; volume loops not written"
            )
            # Expected when the heuristic split the volumes into separate files
            # (e.g. MT on/off); only a problem when coils are still separate
            if "COIL" in order:
                warn(msg)
            else:
                entry["notes"].append(msg)
            order, sizes = [], []
        else:
            # Only for separate coil images in the file (not the number of
            # receive coils, which may have been combined by the scanner)
            if "COIL" in order:
                updates["NumberOfCoils"] = sizes[order.index("COIL")]
            updates["VolumeLoopOrder"] = order
            updates["VolumeLoopSizes"] = sizes

    # Echo times, when echoes are stacked in the volumes
    if "ECHO" in order and method:
        tes_ms = get_array(method, "EffectiveTE")
        n_echoes = sizes[order.index("ECHO")]
        if len(tes_ms) >= n_echoes:
            updates["EchoTimes"] = [round(t / 1e3, 6) for t in tes_ms[:n_echoes]]
            updates["NumberOfEchoes"] = n_echoes
        else:
            warn(f"EffectiveTE has {len(tes_ms)} values for {n_echoes} echoes")

    # DWI side files
    if suffix == "dwi" and method:
        if not get_array(method, "PVM_DwEffBval"):
            warn("dwi without PVM_DwEffBval in the Bruker method; no .bval/.bvec")
        else:
            bvec, bval = bvec_bval_from_method(method)
            entry["files"] += write_bvec_bval(bvec, bval, prefix)
            entry["files"] += write_bmat(method, prefix)
            entry["files"] += write_custom_dwi(method, prefix)
            if n_vols is not None:
                entry["warnings"] += repeat_per_volume(prefix, n_vols)

    # MP2RAGE inversion fields; for a 4D file with both inversions (split by
    # the split_volumes fix), one InversionTime / FlipAngle per inversion
    inv = re.search(r"_inv-(\d+)_", json_path.name)
    if suffix == "MP2RAGE" and method:
        fields, missing = mp2rage_fields(method, int(inv.group(1)) if inv else None)
        updates.update(fields)
        if missing:
            warn(f"MP2RAGE fields missing from the Bruker method: {missing}")

    # DREAM B1 mapping: flip angle of the STEAM preparation
    if suffix == "TB1DREAM" and method:
        ste_flip = pulse_flip_angle(method, "SteamPulse")
        if ste_flip is None:
            warn("TB1DREAM without a SteamPulse flip angle in the Bruker method")
        else:
            updates["StimulatedEchoFlipAngle"] = ste_flip

    sidecar.update(updates)
    json_path.write_text(json.dumps(sidecar, indent=2))
    entry["fields"] = sorted(updates)
    return entry


def add_session_metadata(session_dir: Path, tar_files) -> list:
    """
    Add DICOM metadata to every sidecar of a BIDS session folder (edited in
    place). Returns one QC entry per sidecar. Raises an error when only some
    of the double samples of a series were converted (check_double_samples).
    """
    splits = []
    index = index_bruker_series(tar_files, splits)
    logger.info(f"{len(index)} Bruker enhanced series in {len(tar_files)} tar file(s)")
    headers_cache = {}
    entries = []
    for json_path in sorted(session_dir.rglob("*.json")):
        entry = {
            "file": str(json_path.relative_to(session_dir)),
            "series_number": None,
            "status": "",
            "fields": [],
            "files": [],
            "warnings": [],
            "notes": [],
        }
        entries.append(entry)
        sn = json.loads(json_path.read_text()).get("SeriesNumber")
        if sn is None:
            entry["status"] = "no SeriesNumber"
            continue
        sn = int(sn)
        entry["series_number"] = sn
        if sn not in index:
            entry["status"] = "not Bruker enhanced"
            continue
        if len({tar for tar, _ in index[sn]}) > 1:
            entry["status"] = "skipped"
            entry["warnings"].append(
                f"SeriesNumber {sn} is in more than one study; cannot tell which "
                "DICOM this sidecar came from"
            )
            continue
        if sn not in headers_cache:
            logger.info(f"Reading DICOM headers of series {sn}")
            headers_cache[sn] = read_series_headers(index[sn])
        entry.update(add_series_metadata(json_path, headers_cache[sn], sn))
        entry["status"] = "updated"
        logger.info(
            f"{entry['file']}: fields {entry['fields']}, files {entry['files']}"
            + (f", warnings {entry['warnings']}" if entry["warnings"] else "")
        )
    check_double_samples(splits, entries)
    return entries
