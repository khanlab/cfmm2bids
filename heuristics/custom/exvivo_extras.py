# heuristics/custom/exvivo_extras.py
"""
Hook heudiconv (custom_callable) for ex vivo acquisitions on the Bruker PV360 at 15 T.

Only steps that change which files exist are done here. DICOM header
information (bval/bvec, .bmat, dtiEpiFreeShapes files, echo times, MP2RAGE
parameters, coil / volume loops) is added by the metadata stage
(extract_metadata: true, see workflow/lib/dicom_metadata.py).

Routing by BIDS suffix of the prefix:
  *_MP2RAGE  → split of the 4D [X,Y,Z,2] into inv-1/inv-2 (sidecar copied to both)
  *_MTw  → split of the 4D [X,Y,Z,2] into flip-1_mt-off/flip-1_mt-on + JSON sidecars (MagnetizationTransfer)
  *_dwi / *_MEGRE complex data not split by the clean stage → part-real / part-imag
"""

import glob
import json
import logging
import os
from pathlib import Path

import nibabel as nib

logger = logging.getLogger(__name__)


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


# ── MP2RAGE : split 4D ──────────────────────────────────────────────────────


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


# ── Hook heudiconv ───────────────────────────────────────────────────────────


def custom_callable(prefix, outtypes, item_dicoms):
    logger.debug("custom_callable: prefix=%s", prefix)
    suffix = prefix.split("_")[-1]

    try:
        if suffix == "MTw":
            base = prefix[: -len("_MTw")]
            split_mt3d_to_mts(Path(f"{prefix}.nii.gz"), base)

        elif suffix in ("MEGRE", "dwi"):
            relabel_complex(prefix)  # Does nothing when clean_dicom is true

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

            # The metadata stage adds the fields of each inversion
            for p in split_mp2rage_4d(nii, base):
                write_sidecar(existing, p)

            nii.unlink(missing_ok=True)
            dcm2niix_json.unlink(missing_ok=True)

    except Exception:
        logger.exception(
            "custom_callable: failed on %s (other series are not affected)", prefix
        )
