"""
Snakemake script for the recon stage (after the fix stage, and before gradcorrect).

Combines coils and/or double samples for one subject/session:

- recon.coil_combine: true  -> coil_combine()
- recon.dsamp_combine: true -> dsamp_combine()

Coil combination always runs first. When both are enabled, the coil-combined
files are written to a temporary folder, double samples are then combined
from there, and only the final result is kept in the output folder (series
that were coil-combined but have no double samples are kept as they are).

Only reconned series are written to the output, so everything in the recon
derivatives has been reconned. A QC summary of every series considered (and
the QA figures) is written to the session's qc folder for the recon reports.
"""

# ruff: noqa: E402

import json
import re
import shutil
import tempfile
from pathlib import Path

import nibabel as nib
import numpy as np
from lib import utils

log_file = snakemake.log[0] if snakemake.log else None
logger = utils.setup_logger(log_file)

from lib.rcvr_coil_combine import combine_coils

# DWI files with one entry per volume (repeated per coil and cycle by the
# metadata stage); they are trimmed to one coil's worth of entries
PER_VOLUME_EXTS = (".bval", ".bvec", ".bmat", ".shapeperdir", ".freqs")


def series_files(json_path: Path) -> list:
    """All files of a series: those sharing the JSON sidecar's name."""
    stem = json_path.name[: -len(".json")]
    return sorted(p for p in json_path.parent.iterdir() if p.name.split(".")[0] == stem)


def to_combine_layout(data, order, sizes):
    """
    Reshape (x, y, z, volumes) to the layout combine_coils expects:
    (x, y, z, main loop, repetition loop, coil).

    Volumes are built from the loops in `order` (outer -> inner), with COIL
    first. CYCLE is the repetition loop; any other loops (e.g. DIFFUSION, ECHO)
    are merged into the main loop. Returns the array and the loop indices
    needed to restore the volume order afterwards.
    """
    x, y, z = data.shape[:3]
    inner = list(range(1, len(order)))
    main = [k for k in inner if order[k] != "CYCLE"]
    rep = [k for k in inner if order[k] == "CYCLE"]
    data = data.reshape(x, y, z, *sizes)
    data = data.transpose([0, 1, 2, *[3 + k for k in main + rep], 3])
    n_main = int(np.prod([sizes[k] for k in main]))
    n_rep = sizes[rep[0]] if rep else 1
    data = np.ascontiguousarray(data).reshape(x, y, z, n_main, n_rep, sizes[0])
    return data, (main, rep)


def from_combine_layout(data, order, sizes, loops):
    """Inverse of to_combine_layout for the combined (coil-free) data."""
    main, rep = loops
    x, y, z = data.shape[:3]
    data = data.reshape(x, y, z, *[sizes[k] for k in main + rep])
    inner = list(range(1, len(order)))
    data = data.transpose([0, 1, 2, *[3 + (main + rep).index(k) for k in inner]])
    return data.reshape(x, y, z, -1)


def load_complex(real_path: Path, imag_path: Path):
    """Load a part-real / part-imag pair as one complex64 array."""
    real_img = nib.load(real_path)
    data = np.empty(real_img.shape, dtype=np.complex64)
    data.real = real_img.get_fdata(dtype=np.float32)
    data.imag = nib.load(imag_path).get_fdata(dtype=np.float32)
    return data, real_img


def write_part(
    src_json,
    in_dir,
    out_dir,
    part_data,
    ref_img,
    n_coils,
    json_updates,
    dst_stem=None,
    json_removals=(),
):
    """
    Write one combined part (NIfTI, JSON and its other files) to out_dir.
    The files keep their names, or are renamed to dst_stem when given.
    """
    stem = src_json.name[: -len(".json")]
    sizes = json.loads(src_json.read_text()).get("VolumeLoopSizes", [])
    n_vols_in = int(np.prod(sizes))
    for src in series_files(src_json):
        dst = out_dir / src.relative_to(in_dir)
        if dst_stem:
            dst = dst.with_name(dst_stem + src.name[len(stem) :])
        dst.parent.mkdir(parents=True, exist_ok=True)
        if src.name.endswith(".nii.gz"):
            img = nib.Nifti1Image(part_data, ref_img.affine, ref_img.header)
            img.set_data_dtype(np.float32)
            img.header.set_slope_inter(1, 0)
            nib.save(img, dst)
        elif src.suffix == ".json":
            sidecar = json.loads(src.read_text())
            for key in json_removals:
                sidecar.pop(key, None)
            sidecar.update(json_updates)
            dst.write_text(json.dumps(sidecar, indent=2))
        elif src.suffix in PER_VOLUME_EXTS:
            # Coils are the outer loop, so the first block is one coil's worth
            n_keep = n_vols_in // n_coils
            rows = [
                line.split() for line in src.read_text().splitlines() if line.strip()
            ]
            dst.write_text(
                "".join(
                    " ".join(row[:n_keep] if len(row) == n_vols_in else row) + " \n"
                    for row in rows
                )
            )
        else:
            shutil.copy2(src, dst)


def coil_combine(in_dir: Path, out_dir: Path, qc: dict) -> set:
    """
    Combine coils for the series in in_dir (a BIDS sub-*/ses-* folder), and
    write the results to out_dir, keeping the same relative paths.

    A series is combined when its JSON sidecar has NumberOfCoils > 1 with COIL
    as the outer volume loop (VolumeLoopOrder, written by the metadata stage),
    and both its part-real and part-imag files exist; otherwise it is skipped
    (and reported in the QC). If such a series then fails to combine, the job
    fails. One entry per series is added to qc["series"] for the QC reports.
    Returns the JSON sidecars of the series that were combined.
    """
    combined = set()
    quad_coils = set(qc["quad_coils"])
    real_jsons = sorted(
        p
        for p in in_dir.rglob("*_part-real_*.json")
        if json.loads(p.read_text()).get("NumberOfCoils", 1) > 1
    )
    for real_json in real_jsons:
        sidecar = json.loads(real_json.read_text())
        imag_json = real_json.with_name(
            real_json.name.replace("_part-real_", "_part-imag_")
        )
        name = str(real_json.relative_to(in_dir))[: -len(".json")]
        name = name.replace("_part-real", "")
        order = sidecar.get("VolumeLoopOrder", [])
        sizes = sidecar.get("VolumeLoopSizes", [])
        n_coils = sidecar["NumberOfCoils"]
        coil = sidecar.get("CoilString", "unknown")
        acq_type = sidecar.get("MRAcquisitionType")
        entry = {
            "series": name,
            "coil": coil,
            "quad_coil_listed": coil in quad_coils,
            "n_coils": n_coils,
            "loops": order,
            "loop_sizes": sizes,
            "mr_acquisition_type": acq_type,
            "warnings": [],
        }
        qc["series"].append(entry)

        reason = None
        if not order or order[0] != "COIL":
            reason = f"COIL is not the outer volume loop (VolumeLoopOrder: {order})"
        elif not imag_json.exists():
            reason = f"no part-imag file ({imag_json.name})"
        elif acq_type not in ("2D", "3D"):
            reason = f"unknown MRAcquisitionType: {acq_type}"
        if reason:
            entry.update(status="skipped", reason=reason)
            logger.warning(f"{name}: skipped, {reason}")
            continue

        combine_type = 1 if coil in quad_coils else 2
        if combine_type == 1 and n_coils != 2:
            combine_type = 2
            entry["warnings"].append(
                f"coil is listed as a quad coil but has {n_coils} channels; "
                "combined with combinetype=2"
            )
        acq_dim = 2 if acq_type == "2D" else 3
        fig = qc["figs_dir"] / f"{Path(name).name}.png"
        entry.update(combine_type=combine_type, acq_dim=acq_dim)
        logger.info(
            f"{name}: combining {n_coils} coils ({coil}), combinetype={combine_type}, "
            f"acqDim={acq_dim}, loops {order} {sizes}"
        )
        # Everything indicates this series can be combined, so a failure here
        # fails the job
        try:
            data, ref_img = load_complex(
                real_json.with_name(real_json.name[: -len(".json")] + ".nii.gz"),
                imag_json.with_name(imag_json.name[: -len(".json")] + ".nii.gz"),
            )
            data, loops = to_combine_layout(data, order, sizes)
            data = combine_coils(data, combine_type, acq_dim, qa_fig_name=str(fig))
            data = from_combine_layout(data, order, sizes, loops)
        except Exception as e:
            raise RuntimeError(f"{name}: coil combination failed") from e

        json_updates = {
            "NumberOfCoils": 1,
            "VolumeLoopOrder": order[1:],
            "VolumeLoopSizes": sizes[1:],
            "CoilCombination": {
                "CombineType": combine_type,
                "QuadCoil": combine_type == 1,
                "Prewhitened": True,
                "NumberOfCoilsCombined": n_coils,
            },
        }
        for src_json, part in [(real_json, data.real), (imag_json, data.imag)]:
            write_part(
                src_json,
                in_dir,
                out_dir,
                np.ascontiguousarray(part, dtype=np.float32),
                ref_img,
                n_coils,
                json_updates,
            )
        del data
        combined.update([real_json, imag_json])
        entry.update(
            status="combined", figure=f"figs/{fig.name}" if fig.exists() else None
        )
    return combined


# BIDS entity order (from the BIDS specification), used to put run-<n> where
# it belongs when the combined files of several true runs are numbered
BIDS_ENTITY_ORDER = [
    "sub", "ses", "sample", "task", "tracksys", "acq", "nuc", "voi", "ce",
    "trc", "stain", "rec", "dir", "run", "mod", "echo", "flip", "inv", "mt",
    "part", "proc", "hemi", "space", "split", "recording", "chunk", "seg",
    "res", "den", "label", "desc",
]  # fmt: skip
DS_LABEL = re.compile(r"^(.*?)DS\d+$")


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


def dsamp_base_stem(stems: list) -> tuple:
    """
    Name of the combined file of one series, from the names of its double
    samples (part-real files, ordered by DoubleSampleIndex): what tells the
    double samples apart is removed. That can be
      - a trailing DS<n> in the acq label (acq-dtiDS1 -> acq-dti; acq-DS1 is
        removed entirely), and/or
      - the run entity (run-1 / run-2 -> no run; see dsamp_output_stems for
        true runs).
    Returns (stem, warning): when the names differ in any other way, the first
    double sample's name is kept, with a warning.
    """
    parsed = [parse_stem(stem) for stem in stems]
    fallback = (
        stems[0],
        "the double samples' names do not differ only in a trailing DS<n> of "
        "the acq label or in the run entity, so the combined file is named "
        "after the first double sample; use acq-<label>DS{item:01d} or "
        "run-{item:01d} in the heuristic key",
    )
    if any(p is None for p in parsed) or len({p[1] for p in parsed}) > 1:
        return fallback
    keys = [[k for k, _ in p[0]] for p in parsed]
    if any(k != keys[0] for k in keys):
        return fallback
    labels = list(zip(*[[v for _, v in p[0]] for p in parsed], strict=True))
    differ = {
        k for k, values in zip(keys[0], labels, strict=True) if len(set(values)) > 1
    }
    if not differ or not differ <= {"acq", "run"}:
        return fallback
    entities, suffix = parsed[0]
    if "acq" in differ:
        acqs = labels[keys[0].index("acq")]
        prefixes = {m.group(1) if (m := DS_LABEL.match(a)) else None for a in acqs}
        if len(prefixes) > 1 or None in prefixes:
            return fallback
        entities = set_entity(entities, "acq", prefixes.pop() or None)
    if "run" in differ:
        entities = set_entity(entities, "run", None)
    return build_stem(entities, suffix), None


def dsamp_output_stems(groups: dict) -> dict:
    """
    {group key: (output stem of the part-real file, warning or None)} for the
    double-sample groups of dsamp_combine.

    The double samples of one true run come from the same DICOM series
    (same SourceSeriesNumber). When the heuristic numbers all of them
    together (e.g. run-{item} over two runs of two double samples gives run-1
    to run-4), the combined files of the true runs get the same name from
    dsamp_base_stem; they are then numbered run-1, run-2, ... in order of
    acquisition (AcquisitionTime, then SourceSeriesNumber).
    """
    names = {}
    for key, members in groups.items():
        names[key] = dsamp_base_stem([m[0].name[: -len(".json")] for m in members])
    by_name = {}
    for key, (stem, warning) in names.items():
        if warning is None:
            by_name.setdefault((key[0], stem), []).append(key)
    for (_, stem), keys in by_name.items():
        if len(keys) < 2:
            continue
        keys.sort(
            key=lambda k: (
                str(groups[k][0][1].get("AcquisitionTime", "")),
                k[1] if k[1] is not None else -1,
            )
        )
        entities, suffix = parse_stem(stem)
        for run, key in enumerate(keys, start=1):
            names[key] = (
                build_stem(set_entity(entities, "run", str(run)), suffix),
                None,
            )
    return names


def imag_of(json_path: Path) -> Path:
    """The part-imag file matching a part-real file."""
    return json_path.with_name(json_path.name.replace("_part-real_", "_part-imag_"))


def load_volumes(json_path: Path):
    """Load a part-real/part-imag pair (given its part-real JSON) as (x, y, z, vols)."""
    real_nii = json_path.with_name(json_path.name[: -len(".json")] + ".nii.gz")
    imag_nii = imag_of(real_nii)
    data, ref_img = load_complex(real_nii, imag_nii)
    return data.reshape(*data.shape[:3], -1), ref_img


def dsamp_combine(in_dir: Path, out_dir: Path, qc: dict) -> set:
    """
    Combine double samples for the series in in_dir (a BIDS sub-*/ses-* folder),
    and write the results to out_dir, keeping the same relative folders.

    The double samples of a series are the complex (part-real/part-imag) files
    with the same SourceSeriesNumber, ordered by DoubleSampleIndex (both written
    by the metadata stage from the clean stage's private DICOM block). They are
    stacked along a new last axis and combined with combine_coils, using
    combinetype=3 (sensitivities estimated from the data, no prewhitening).
    The result keeps the sidecar and other files of the first double sample,
    with what tells the double samples' names apart removed (see
    dsamp_output_stems; true runs are numbered run-<n>). A series with only
    one double sample fails the job (the others were lost during
    conversion). Series that cannot be combined (coils not combined,
    mismatched volume loops, ...) are skipped and reported in the QC; a
    failure once combining has started fails the job. One entry per series
    is added to qc["dsamp_series"].
    Returns the JSON sidecars of the double samples that were combined.
    """
    combined = set()
    groups, entries = {}, []
    for json_path in sorted(in_dir.rglob("*.json")):
        sidecar = json.loads(json_path.read_text())
        if "DoubleSampleIndex" not in sidecar or "_part-imag_" in json_path.name:
            continue
        key = (json_path.parent, sidecar.get("SourceSeriesNumber"))
        groups.setdefault(key, []).append((json_path, sidecar))

    for members in groups.values():
        members.sort(key=lambda m: m[1]["DoubleSampleIndex"])
    out_names = dsamp_output_stems(groups)
    out_stems = set()
    for (folder, source_series), members in groups.items():
        first_json, first = members[0]
        rel_dir = folder.relative_to(in_dir)
        out_stem, name_warning = out_names[(folder, source_series)]
        name = str(rel_dir / out_stem.replace("_part-real", ""))
        indices = [m[1]["DoubleSampleIndex"] for m in members]
        order = first.get("VolumeLoopOrder", [])
        sizes = first.get("VolumeLoopSizes", [])
        acq_type = first.get("MRAcquisitionType")
        entry = {
            "series": name,
            "source_series_number": source_series,
            "double_samples": [
                str(rel_dir / m[0].name[: -len(".json")]) for m in members
            ],
            "double_sample_indices": indices,
            "loops": order,
            "loop_sizes": sizes,
            "mr_acquisition_type": acq_type,
            "warnings": [name_warning] if name_warning else [],
        }
        entries.append(entry)
        times = {m[1].get("AcquisitionTime") for m in members}
        if len(times) > 1:
            entry["warnings"].append(
                f"the double samples have different AcquisitionTime "
                f"({', '.join(sorted(map(str, times)))}); check that they come "
                "from the same scan"
            )

        if len(members) < 2:
            # The metadata stage already fails on this; kept as a safeguard
            raise RuntimeError(
                f"{name}: only one double sample (DoubleSampleIndex {indices[0]}, "
                f"{first_json.name}). The other double samples were most likely "
                "overwritten during conversion because the heuristic gives them "
                "the same file name: include {item} in the key's template, e.g. "
                "run-{item:01d} or acq-<label>DS{item:01d}."
            )
        reason = None
        if "_part-real_" not in first_json.name:
            reason = "not complex (no part-real/part-imag files)"
        elif len(set(indices)) != len(indices):
            reason = f"repeated DoubleSampleIndex values {indices}"
        elif any(m[1].get("NumberOfCoils", 1) > 1 for m in members):
            reason = "coils are not combined (enable recon.coil_combine)"
        elif missing := [m[0].name for m in members if not imag_of(m[0]).exists()]:
            reason = f"no part-imag file for {', '.join(missing)}"
        elif any(
            (m[1].get("VolumeLoopOrder", []), m[1].get("VolumeLoopSizes", []))
            != (order, sizes)
            for m in members
        ):
            reason = "the double samples have different volume loops"
        elif acq_type not in ("2D", "3D"):
            reason = f"unknown MRAcquisitionType: {acq_type}"
        elif out_stem in out_stems:
            reason = f"another series is also written as {out_stem}"
        if reason:
            entry.update(status="skipped", reason=reason)
            logger.warning(f"{name}: skipped, {reason}")
            continue
        out_stems.add(out_stem)

        # Per-volume DWI files are taken from the first double sample
        for ext in PER_VOLUME_EXTS:
            texts = {
                p.read_text()
                for m in members
                if (p := m[0].with_name(m[0].name[: -len(".json")] + ext)).exists()
            }
            if len(texts) > 1:
                entry["warnings"].append(
                    f"the {ext} files of the double samples differ; those of "
                    "the first double sample are used"
                )

        acq_dim = 2 if acq_type == "2D" else 3
        fig = qc["figs_dir"] / f"{Path(name).name}_dsamp.png"
        entry.update(combine_type=3, acq_dim=acq_dim)
        logger.info(
            f"{name}: combining {len(members)} double samples "
            f"(SourceSeriesNumber {source_series}), acqDim={acq_dim}, "
            f"loops {order} {sizes}"
        )
        # Everything indicates this series can be combined, so a failure here
        # fails the job
        try:
            volumes, ref_img = [], None
            for m in members:
                data, img = load_volumes(m[0])
                ref_img = img if ref_img is None else ref_img
                volumes.append(data)
            n_vols = volumes[0].shape[-1]
            if any(v.shape != volumes[0].shape for v in volumes):
                raise ValueError(f"image shapes differ: {[v.shape for v in volumes]}")
            if order and int(np.prod(sizes)) != n_vols:
                raise ValueError(
                    f"volume loops {order} {sizes} do not match {n_vols} volumes"
                )
            loop_order, loop_sizes = (order, sizes) if order else (["VOLUME"], [n_vols])
            # Double samples become the outer volume loop, in place of coils
            data = np.concatenate(volumes, axis=-1)
            del volumes
            loop_order = ["DSAMP", *loop_order]
            loop_sizes = [len(members), *loop_sizes]
            data, loops = to_combine_layout(data, loop_order, loop_sizes)
            data = combine_coils(data, 3, acq_dim, qa_fig_name=str(fig))
            data = from_combine_layout(data, loop_order, loop_sizes, loops)
            if len(ref_img.shape) == 3:
                data = data[..., 0]
        except Exception as e:
            raise RuntimeError(f"{name}: double-sample combination failed") from e

        real_jsons = [m[0] for m in members]
        imag_jsons = [imag_of(j) for j in real_jsons]
        for part_jsons, part, part_label in [
            (real_jsons, data.real, "real"),
            (imag_jsons, data.imag, "imag"),
        ]:
            src_json = part_jsons[0]
            json_updates = {
                "DoubleSampleCombination": {
                    "CombineType": 3,
                    "NumberOfSamplesCombined": len(members),
                    # SeriesNumber of each double sample (of this part)
                    "SeriesNumbers": [
                        json.loads(j.read_text()).get("SeriesNumber")
                        for j in part_jsons
                    ],
                },
            }
            write_part(
                src_json,
                in_dir,
                out_dir,
                np.ascontiguousarray(part, dtype=np.float32),
                ref_img,
                1,
                json_updates,
                dst_stem=out_stem.replace("_part-real_", f"_part-{part_label}_"),
                json_removals=("DoubleSampleIndex",),
            )
        del data
        combined.update(real_jsons + imag_jsons)
        entry.update(
            status="combined", figure=f"figs/{fig.name}" if fig.exists() else None
        )
    qc["dsamp_series"] += entries
    return combined


def keep_series(in_dir: Path, out_dir: Path, done: set) -> None:
    """Copy the series of in_dir not in done (JSON sidecars) to out_dir."""
    for json_path in sorted(in_dir.rglob("*.json")):
        if json_path in done:
            continue
        for src in series_files(json_path):
            dst = out_dir / src.relative_to(in_dir)
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)


def main():
    in_dir = Path(snakemake.input.bids_subj_dir)
    out_dir = Path(snakemake.output.bids_subj_dir)
    figs_dir = Path(snakemake.output.qc_figs)
    figs_dir.mkdir(parents=True, exist_ok=True)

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

    qc = {
        "subject": snakemake.wildcards.subject,
        "session": snakemake.wildcards.session,
        "steps": [step.__name__ for step in steps],
        "quad_coils": list(snakemake.params.quad_coils),
        "figs_dir": figs_dir,
        "series": [],
        "dsamp_series": [],
    }

    # Intermediate results go to a temporary folder next to the output
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix=f".tmp_{out_dir.name}_", dir=out_dir.parent))
    try:
        src = in_dir
        for i, step in enumerate(steps):
            dst = out_dir if i == len(steps) - 1 else tmp_dir / step.__name__
            dst.mkdir(parents=True, exist_ok=True)
            logger.info(f"{step.__name__}: {src} -> {dst}")
            done = step(src, dst, qc)
            if src != in_dir:
                # Earlier steps' results that this step did not change
                keep_series(src, dst, done)
            src = dst
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    qc["figs_dir"] = str(figs_dir)
    Path(snakemake.output.qc_summary).write_text(json.dumps(qc, indent=2))


main()
