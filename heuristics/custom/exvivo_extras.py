# heuristics/custom/exvivo_extras.py
"""
Hook heudiconv (custom_callable) for ex vivo acquisitions on the Bruker PV360 at 15 T.

Routing by BIDS suffix of the prefix:
  *_dwi      → bvec/bval delegated to custom.bruker (manages the OGSE), + .bmat
  *_MP2RAGE  → split of the 4D [X,Y,Z,2] into inv-1/inv-2 + JSON sidecars (Bruker parameters)
  *_MTw  → split of the 4D [X,Y,Z,2] into flip-1_mt-off/flip-1_mt-on + JSON sidecars (MagnetizationTransfer)
  *_MEGRE  → echo times + volume loop structure in the JSON sidecars
  *_dwi / *_MEGRE complex data not split by the clean stage → part-real / part-imag
"""

import glob
import json
import logging
import os
import re
import stat
from pathlib import Path

import nibabel as nib
import numpy as np
import pydicom

from custom.bruker import get_bvec_bval, write_bvec_bval

logger = logging.getLogger(__name__)

BRUKER_METHOD_TAG = (0x0177, 0x1100)
GAMMA_H = 42.577478518  # (MHz/T)


def _ensure_writable(path: Path):
    """heudiconv writes its outputs read-only; restore owner-write before editing in place."""
    try:
        os.chmod(path, os.stat(path).st_mode | stat.S_IWUSR)
    except OSError:
        logger.warning("Could not chmod +w %s", path)


# ── Parser JCAMP-DX ─────────────────────────────


def parse_method(lines: list) -> dict:
    """Parses the Bruker PV360 (JCAMP-DX) method file. Keys without ‘$’.
    Returns {key: [tokens]} (consumed dimension) or {key: ‘string’}."""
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
            total = 1
            for d in dims:
                total *= d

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


def get_floats(params: dict, key: str) -> list:
    val = params.get(key)
    if val is None:
        return []
    if isinstance(val, list):
        out = []
        for v in val:
            try:
                out.append(float(v))
            except ValueError:
                pass
        return out
    try:
        return [float(str(val).strip())]
    except ValueError:
        return []


def get_float(params: dict, key: str, default=None):
    v = get_floats(params, key)
    return v[0] if v else default


def read_method(dcm_path) -> dict | None:
    """Reads the private tag “Bruker” and returns parse_method(...), or None if it is absent.
    dcm_path may also be an already-read pydicom Dataset."""
    if isinstance(dcm_path, pydicom.Dataset):
        H = dcm_path
    else:
        H = pydicom.dcmread(str(dcm_path), stop_before_pixels=True, force=True)
    elem = H.get(BRUKER_METHOD_TAG)
    if elem is None or not getattr(elem, "value", None):
        logger.warning("Bruker method tag missing/empty in %s", dcm_path)
        return None
    raw = elem.value
    text = raw.decode("utf-8", errors="replace") if isinstance(raw, bytes) else str(raw)
    return parse_method(text.splitlines())


# ── DWI : .bmat (bvec and bval are managed by custom.bruker) ─────────────────────


def write_bmat(method: dict, out_basename: str):
    """Wrote {out_basename}.bmat (9 lines) from PVM_DwBMat.
    parse_method has already processed the header (n,3,3) → no offset, unlike
    the old standalone version, which used [5:] with simple_jcamp_parse."""
    raw = method.get("PVM_DwBMat")
    if not raw:
        logger.warning("PVM_DwBMat mising ; .bmat not written for %s", out_basename)
        return
    bmat = np.asarray([float(x) for x in raw], dtype=np.float32).reshape(-1, 9).T
    with open(f"{out_basename}.bmat", "w") as fp:
        for row in bmat:
            fp.write(" ".join(str(v) for v in row) + " \n")
    logger.info(".bmat written : %s.bmat (%d volumes)", out_basename, bmat.shape[1])


def write_custom_dwi(method: dict, out_basename: str):
    """Writes custom sidecar info for the dtiEpiFreeShapes sequence:
    {out_basename}.shapeperdir, .shp{n} (one per gradient shape) and .freqs."""
    if not method.get("DwShapesOn") or int(method.get("DwNShapes", 0)) == 0:
        return
    n_shapes = int(method["DwNShapes"])
    # Arrays as floats, expanding JCAMP run-length tokens such as "@12*(0)"
    arrays = {
        key: [
            float(v)
            for t in method.get(key, [])
            for v in (
                [t[t.index("(") + 1 : -1]] * int(t[1 : t.index("*")])
                if t.startswith("@")
                else [t]
            )
        ]
        for key in (
            "DwShapePerDir",
            "DwShapeDurs",
            "DwShapePoints",
            "DwShapeSeps",
            "DwGradShapeArray",
        )
    }
    # Shapes per direction
    shape_per_dir = np.array(arrays["DwShapePerDir"], dtype=int) - 1
    with open(f"{out_basename}.shapeperdir", "w") as fp:
        fp.write(" ".join(str(v) for v in shape_per_dir) + " \n")
    # The actual shapes
    shape_dt = np.array(arrays["DwShapeDurs"]) / np.array(arrays["DwShapePoints"])
    shape_gaps = np.array(arrays["DwShapeSeps"]) - np.array(arrays["DwShapeDurs"])
    Nzeros_gap = np.round(shape_gaps // shape_dt).astype(int)
    # for DwGradShapeArray:
    # axis 0 is shape number
    # axis 1 is the diffusion gradient shape
    # axis 2 is 6 elements. First three are gx,gy,gz for before 180 pulse, while next three are gx,gy,gz for after
    shape_all = np.reshape(np.array(arrays["DwGradShapeArray"]), (n_shapes, -1, 6))
    cent_mean = np.zeros(n_shapes)
    for ns in range(n_shapes):
        # write files, including a header
        # also build a unified shape that we can calculate q-spectra and centroids from
        shp_a = shape_all[ns, :, :].T
        shp_net = np.concat(
            (-shp_a[0:3, :], np.zeros((3, Nzeros_gap[ns])), shp_a[3:6, :]), axis=1
        )
        q = np.cumsum(shp_net, axis=1)
        # Find centroids
        Q = np.fft.fft(q, axis=1)
        freq = np.fft.fftfreq(shp_net.shape[1], d=shape_dt[ns] / 1000)
        Q = Q[:, 0 : Q.shape[1] // 2]
        freq = freq[0 : Q.shape[1]]
        Q[0] = Q[0] / 2  # needed for accurate 1-sided fft.
        Q = np.abs(Q) ** 2  # spectral power
        # Find rank of b-matrix
        bm = np.zeros((3, 3))
        for n0 in range(3):
            for n1 in range(n0 + 1):
                bm[n0, n1] = np.sum(q[n0, :] * q[n1, :])
                bm[n1, n0] = bm[n0, n1]
        eigenvals = np.abs(np.linalg.eigvals(bm))
        eigenvals = eigenvals / eigenvals.max()
        brank = round(sum(eigenvals), 2)
        # Don't throw nan warnings, which can happen for a gradient with all zeros
        with np.errstate(invalid="ignore"):
            cents = np.sum(Q * freq[None, :], axis=1) / np.sum(Q, axis=1)
        cent_mean[ns] = np.nanmean(cents)
        with open(f"{out_basename}.shp{ns}", "w") as fp:
            fp.write(f"# DWI Gradient Shape {ns}\n")
            fp.write("# the rows after this header correspond to:\n")
            fp.write("#  temporal spacing between points in ms\n")
            fp.write(
                "#  dead time between gradient shapes before and after 180 RF pulse, in ms\n"
            )
            fp.write(
                "#  q-spectra centroids for each of gx, gy, gz, in Hz. Will be nan if g is all zeros\n"
            )
            fp.write("#  rank of bmatrix\n")
            fp.write("#  gradient amplitudes for gx of pre 180 shape\n")
            fp.write("#  gradient amplitudes for gy of pre 180 shape\n")
            fp.write("#  gradient amplitudes for gz of pre 180 shape\n")
            fp.write("#  gradient amplitudes for gx of post 180 shape\n")
            fp.write("#  gradient amplitudes for gy of post 180 shape\n")
            fp.write("#  gradient amplitudes for gz of post 180 shape\n")
            fp.write(
                "# Note that the gradient amplitudes are normalized to max of 1; actual magnitudes can be calculated with help from .bval table and .shapeperdir file\n"
            )
            fp.write(f"{shape_dt[ns]} \n")
            fp.write(f"{shape_gaps[ns]} \n")
            fp.write(" ".join(str(c) for c in cents) + " \n")
            fp.write(f"{brank} \n")
            for row in shp_a:
                fp.write(" ".join(str(v) for v in row) + " \n")
    # Write out frequencies into a file for all shapes
    with open(f"{out_basename}.freqs", "w") as fp:
        fp.write(" ".join(f"{cent_mean[v]:.2f}" for v in shape_per_dir) + " \n")
    logger.info(
        "Custom DWI files written : %s.shapeperdir/.shp*/.freqs (%d shapes)",
        out_basename,
        n_shapes,
    )


def repeat_dwi_per_volume(out_basename: str):
    """Repeat the per-direction DWI sidecar files to one entry per volume.

    When a nifti has more volumes than diffusion directions (e.g. coils and
    cycles of complex data, ordered coil, cycle, then direction as the inner
    loop), each row of .bval/.bvec/.bmat/.shapeperdir/.freqs is repeated
    to match the number of volumes.
    """
    nii = Path(f"{out_basename}.nii.gz")
    if not nii.exists():
        logger.warning("DWI repeat: %s not found ; skip.", nii)
        return
    img = nib.load(str(nii))
    n_vols = img.shape[3] if img.ndim == 4 else 1

    for ext in ("bval", "bvec", "bmat", "shapeperdir", "freqs"):
        path = Path(f"{out_basename}.{ext}")
        if not path.exists():
            continue
        rows = [line.split() for line in path.read_text().splitlines() if line.strip()]
        n_dirs = len(rows[0])
        if n_dirs == n_vols:
            continue
        if n_vols % n_dirs:
            logger.warning(
                "DWI repeat: %d volumes is not a multiple of %d entries in %s ; skip.",
                n_vols,
                n_dirs,
                path,
            )
            continue
        _ensure_writable(path)
        path.write_text(
            "".join(" ".join(row * (n_vols // n_dirs)) + " \n" for row in rows)
        )
        logger.info("DWI repeat: %s repeated %dx", path.name, n_vols // n_dirs)


# ── Magnetization Transfert: split 4D + rename   ──────────────


def split_mt3d_to_mts(nifti_path, base_prefix, fa_value=9):
    """Split the MT3D 4D [X,Y,Z,2] into two MTS files: vol. 0 = MToff, vol. 1 = MTon.
    base_prefix = prefix WITHOUT suffix; entities are already in the correct BIDS order
    """
    img = nib.load(str(nifti_path))
    data = img.get_fdata()
    if data.ndim != 4 or data.shape[3] != 2:
        raise ValueError(
            f"MT3D: 4D [X,Y,Z,2] expected, {data.shape} obtained for {nifti_path}"
        )

    src_json = nifti_path.with_suffix("").with_suffix(".json")
    existing = (
        json.loads(src_json.read_text(encoding="utf-8")) if src_json.exists() else {}
    )

    for idx, state in enumerate(["off", "on"]):  # vol 0 = MToff, vol 1 = MTon
        out = nib.Nifti1Image(data[..., idx], img.affine, img.header)
        out_base = f"{base_prefix}_mt-{state}_MTS"
        nib.save(out, f"{out_base}.nii.gz")
        sidecar = dict(existing)
        sidecar["MagnetizationTransfer"] = state == "on"
        sidecar.setdefault("FlipAngle", fa_value)
        if "RepetitionTime" in sidecar:
            sidecar["RepetitionTimeExcitation"] = sidecar.pop("RepetitionTime")
        with open(f"{out_base}.json", "w") as f:
            json.dump(sidecar, f, indent=2)
        logger.info("MT3D → %s (MT=%s)", os.path.basename(out_base), state == "on")

    nifti_path.unlink(missing_ok=True)
    src_json.unlink(missing_ok=True)


# ── MP2RAGE : extraction params + split 4D ──────────────


def extract_mp2rage_params(method: dict) -> dict:
    """MP2RAGE settings with official BIDS names."""
    frq = get_float(method, "PVM_FrqRef")
    b0 = round(frq / GAMMA_H, 4) if frq else None

    tr_ms = get_float(method, "PVM_RepetitionTime")
    rtp = round(tr_ms / 1e3, 6) if tr_ms else None

    tre_ms = get_float(method, "EchoRepTime")
    rte = round(tre_ms / 1e3, 6) if tre_ms else None

    ti_ms = get_floats(method, "MPRAGE_InversionTime")
    tis = [round(v / 1e3, 6) for v in ti_ms]

    fas = get_floats(method, "MPRAGE_FlipAngle")

    overscans = get_floats(method, "PVM_EncPftOverscans")
    matrix = get_floats(method, "PVM_Matrix")
    if len(matrix) >= 3:
        number_shots = int(matrix[2])
    elif len(overscans) >= 3:
        number_shots = int(overscans[2]) * 2  # approximation
    else:
        number_shots = None

    missing = []
    for name, val in [
        ("MagneticFieldStrength", b0),
        ("RepetitionTimePreparation", rtp),
        ("RepetitionTimeExcitation", rte),
        ("InversionTime", tis or None),
        ("FlipAngle", fas or None),
        ("NumberShots", number_shots),
    ]:
        if val is None or val == []:
            missing.append(name)
            logger.warning("MP2RAGE parameter missing: %s", name)

    return {
        "MagneticFieldStrength": b0,
        "RepetitionTimePreparation": rtp,
        "RepetitionTimeExcitation": rte,
        "InversionTime": tis,  # [TI1, TI2]
        "FlipAngle": fas,  # [FA1, FA2]
        "NumberShots": number_shots,
        "_missing": missing,
    }


def build_sidecar(params: dict, inv_index: int, existing_json: dict = None) -> dict:
    """BIDS sidecar for inv_index (1 or 2), merged with the dcm2niix JSON."""
    i = inv_index - 1
    sidecar = existing_json.copy() if existing_json else {}

    if params.get("MagneticFieldStrength") is not None:
        sidecar["MagneticFieldStrength"] = params["MagneticFieldStrength"]
    if params.get("RepetitionTimePreparation") is not None:
        sidecar["RepetitionTimePreparation"] = params["RepetitionTimePreparation"]
    if params.get("RepetitionTimeExcitation") is not None:
        sidecar["RepetitionTimeExcitation"] = params["RepetitionTimeExcitation"]
    if params.get("NumberShots") is not None:
        sidecar["NumberShots"] = params["NumberShots"]

    tis = params.get("InversionTime", [])
    fas = params.get("FlipAngle", [])
    if len(tis) > i:
        sidecar["InversionTime"] = tis[i]
    if len(fas) > i:
        sidecar["FlipAngle"] = fas[i]

    return sidecar


def split_mp2rage_4d(nifti_path, base_prefix: str) -> list:
    """Split {…}_MP2RAGE.nii.gz [X,Y,Z,2] → {base}_inv-{1,2}_part-mag_MP2RAGE.nii.gz."""
    img = nib.load(str(nifti_path))
    data = img.get_fdata()
    if data.ndim != 4 or data.shape[3] != 2:
        raise ValueError(
            f"MP2RAGE 4D attendu [X,Y,Z,2], obtenu {data.shape} pour {nifti_path}"
        )
    paths = []
    for idx in (0, 1):
        vol = nib.Nifti1Image(data[..., idx], img.affine, img.header)
        out_path = Path(f"{base_prefix}_inv-{idx + 1}_part-mag_MP2RAGE.nii.gz")
        nib.save(vol, str(out_path))
        logger.info("Volume INV%d écrit : %s", idx + 1, out_path)
        paths.append(out_path)
    return paths


def write_sidecar(sidecar: dict, nii_path: Path):
    json_path = nii_path.with_suffix("").with_suffix(".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(sidecar, f, indent=2)
    logger.info("Sidecar written : %s", json_path)


# ── Complex part labelling (clean_dicom: false) ──────────────────────────────


def relabel_complex(prefix) -> list:
    """Label the real/imaginary outputs of a complex series that was not split.

    With clean_dicom: true, the clean stage splits complex series into one
    series per component, and the heuristic already names them part-real /
    part-imag. Otherwise dcm2niix writes {prefix}1.* / {prefix}2.*; these are
    renamed to {stem}_part-real/imag_{suffix}.* from the ImageType in the JSON
    sidecar (the number is only cross-checked: 1=imag, 2=real).

    Returns the output prefixes of the series: the renamed ones, plus prefix
    itself if it was written as a single file.
    """
    stem, suffix = prefix.rsplit("_", 1)
    expected_by_num = {"1": "imag", "2": "real"}
    out_prefixes = []

    for js in sorted(glob.glob(f"{prefix}[0-9]*.json")):
        num = js[len(prefix) : -len(".json")]
        if not num.isdigit():
            continue
        itype = json.loads(Path(js).read_text(encoding="utf-8")).get("ImageType", [])
        if "REAL" in itype:
            part = "real"
        elif "IMAGINARY" in itype:
            part = "imag"
        else:
            logger.warning(
                "Complex: ImageType=%s without REAL/IMAGINARY for %s ; left as is",
                itype,
                os.path.basename(js),
            )
            continue
        if expected_by_num.get(num, part) != part:
            logger.warning(
                "Complex: %s is part-%s from ImageType but number %s expects "
                "part-%s ; CHECK.",
                os.path.basename(js),
                part,
                num,
                expected_by_num[num],
            )

        newbase = f"{stem}_part-{part}_{suffix}"
        for f in glob.glob(f"{prefix}{num}.*"):
            os.replace(f, newbase + f[len(prefix) + len(num) :])
        logger.info("Complex: %s%s → %s", os.path.basename(prefix), num, newbase)
        out_prefixes.append(newbase)

    if Path(f"{prefix}.json").exists():
        out_prefixes.append(prefix)
    return out_prefixes


def write_megre_echo_times(method, prefix):
    """Store Bruker echo times in the MEGRE sidecar as a CUSTOM (non-BIDS) field.

    Echoes/channels stay stacked inside the NIfTI (complex data kept for the
    downstream QSM reconstruction), so these files are NOT valid BIDS MEGRE
    (the collection requires one file per `echo-`). They must go to .bidsignore.
    The custom fields below document the echo structure for the QSM pipeline.

    method : parsed Bruker method dict (from read_method)
    prefix : output prefix WITHOUT extension (e.g. ..._acq-qsm_run-01_part-real)
    """
    if method is None:
        logger.warning("MEGRE TE: no method for %s ; skip.", prefix)
        return

    tes_ms = get_floats(method, "EffectiveTE")
    if not tes_ms:
        logger.warning("MEGRE TE: EffectiveTE missing for %s ; skip.", prefix)
        return

    js = Path(f"{prefix}.json")
    if not js.exists():
        logger.warning("MEGRE TE: sidecar missing for %s", js)
        return

    sc = json.loads(js.read_text(encoding="utf-8"))
    sc["EchoTimes"] = [round(t / 1e3, 6) for t in tes_ms]  # ms → s, custom (plural)
    sc["NumberOfEchoes"] = int(get_float(method, "PVM_NEchoImages") or len(tes_ms))

    _ensure_writable(js)
    js.write_text(json.dumps(sc, indent=2), encoding="utf-8")
    logger.info(
        "MEGRE TE written (%d echoes) : %s", len(tes_ms), os.path.basename(prefix)
    )


# ── Coil / volume loop structure (used by the recon stage) ─────────────────


def write_volume_loops(ds, prefixes):
    """Record how the 4th NIfTI dimension is built, for the recon stage.

    Adds custom sidecar fields:
      NumberOfCoils    : coils still separate in the data (1 = already combined)
      VolumeLoopOrder  : loops making up the volumes, outer → inner (e.g. ["COIL", "ECHO"])
      VolumeLoopSizes  : size of each loop

    The loops are the DimensionIndexSequence dims with more than one value,
    excluding slices (dim 3) and COMPLEX (dcm2niix writes real/imag to separate
    files). dcm2niix orders volumes in DimensionIndexSequence order when
    TemporalPositionIndex is constant (unsplit data) or equals the volume number
    (data from split_dicom). Fields are only written when the loop sizes match
    the NIfTI volume count.

    ds       : full DICOM header of the series (pydicom Dataset)
    prefixes : output prefixes WITHOUT extension, one per NIfTI of the series
    """
    labels = [
        str(d.get("DimensionDescriptionLabel", "")).upper()
        for d in ds.get("DimensionIndexSequence", [])
    ]
    frames = ds.get("PerFrameFunctionalGroupsSequence", [])
    if not labels or not frames:
        logger.warning("Volume loops: no dimension info in DICOM ; skip.")
        return
    contents = [f.FrameContentSequence[0] for f in frames]
    divs = [list(c.DimensionIndexValues) for c in contents]
    order, sizes = [], []
    for k, label in enumerate(labels):
        n = len({d[k] for d in divs})
        if n > 1 and label not in ("COMPLEX", "SLICE", "SLICE PACKAGE"):
            order.append(label)
            sizes.append(n)
    n_tpi = len({c.get("TemporalPositionIndex") for c in contents})

    for prefix in prefixes:
        nii, js = Path(f"{prefix}.nii.gz"), Path(f"{prefix}.json")
        if not nii.exists() or not js.exists():
            logger.warning("Volume loops: NIfTI/sidecar missing for %s ; skip.", prefix)
            continue
        shape = nib.load(nii).shape
        n_vols = shape[3] if len(shape) > 3 else 1
        if int(np.prod(sizes)) != n_vols or n_tpi not in (1, n_vols):
            logger.warning(
                "Volume loops: %s sizes %s (TPI values: %d) do not match %d volumes "
                "in %s ; fields not written.",
                order,
                sizes,
                n_tpi,
                n_vols,
                nii.name,
            )
            continue
        sc = json.loads(js.read_text(encoding="utf-8"))
        sc["NumberOfCoils"] = sizes[order.index("COIL")] if "COIL" in order else 1
        sc["VolumeLoopOrder"] = order
        sc["VolumeLoopSizes"] = sizes
        _ensure_writable(js)
        js.write_text(json.dumps(sc, indent=2), encoding="utf-8")
        logger.info("Volume loops %s %s : %s", order, sizes, nii.name)


# ── Hook heudiconv ───────────────────────────────────────────────────────────


def custom_callable(prefix, outtypes, item_dicoms):
    logger.debug("custom_callable: prefix=%s", prefix)
    suffix = prefix.split("_")[-1]

    try:
        if suffix == "MTw":
            base = prefix[: -len("_MTw")]
            split_mt3d_to_mts(Path(f"{prefix}.nii.gz"), base)
            return

        if not item_dicoms:
            logger.warning("custom_callable: No DICOM for %s ; skip.", prefix)
            return
        dcm = item_dicoms[0]

        if suffix == "MEGRE":
            ds = pydicom.dcmread(str(dcm), stop_before_pixels=True, force=True)
            method = read_method(ds)
            out_prefixes = relabel_complex(prefix) # Does nothing when clean_dicom is true
            for out_prefix in out_prefixes:
                write_megre_echo_times(method, out_prefix)
            write_volume_loops(ds, out_prefixes)
            return

        elif suffix == "dwi":
            ds = pydicom.dcmread(str(dcm), stop_before_pixels=True, force=True)
            method = read_method(ds)
            bvec, bval = get_bvec_bval(dcm)
            out_prefixes = relabel_complex(prefix) # Does nothing when clean_dicom is true
            for out_prefix in out_prefixes:
                if bvec is not None:
                    write_bvec_bval(bvec, bval, out_prefix)
                if method:
                    write_bmat(method, out_prefix)
                    write_custom_dwi(method, out_prefix)
                repeat_dwi_per_volume(out_prefix)
            write_volume_loops(ds, out_prefixes)

        elif suffix == "MP2RAGE":
            nii = Path(f"{prefix}.nii.gz")
            if not nii.exists():
                logger.warning("MP2RAGE 4D not found : %s ; skip.", nii)
                return
            base = prefix[: -len("_MP2RAGE")]

            existing = {}
            dcm2niix_json = Path(f"{prefix}.json")
            if dcm2niix_json.exists():
                existing = json.loads(dcm2niix_json.read_text(encoding="utf-8"))

            method = read_method(dcm)
            params = extract_mp2rage_params(method) if method else {}

            inv_paths = split_mp2rage_4d(nii, base)
            for inv_idx, p in enumerate(inv_paths, start=1):
                write_sidecar(build_sidecar(params, inv_idx, existing), p)

            nii.unlink(missing_ok=True)
            dcm2niix_json.unlink(missing_ok=True)

    except Exception:
        logger.exception(
            "custom_callable: failed on %s (other series are not affected)", prefix
        )
