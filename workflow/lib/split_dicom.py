"""
Split complex Bruker enhanced DICOMs so that dcm2niix can convert them.

dcm2niix fails on some complex (real/imaginary) Bruker series:

- With double sampling, it stops with "No valid DICOM images were found".
- With more than 65535 frames (slices x all higher dimensions), it reports
  "Too many slices to track dimensions" and collapses everything into dim 2.
- With a CYCLE dimension, Bruker stores the cycle number in
  TemporalPositionIndex, and dcm2niix takes that as the number of volumes, so
  coils and diffusion directions end up stacked in the slice dimension.

This module finds those series and splits each one into one file per
(complex component, double sample). If a file would still have more than
65535 frames, it is also split by cycle. Coils stay together in each file.

In every output file the dimensions are reordered so the volumes are ordered
with coil as the outer loop, then cycle, then any other dimension, and
diffusion as the inner loop. TemporalPositionIndex is set to the volume
number, so dcm2niix counts the volumes correctly.

It can be used as a library (see ``needs_split`` and ``split_bruker_dicoms``)
or from the command line on a directory of .dcm files from one series:

    python workflow/lib/split_dicom.py <input_dir> <output_dir>
"""

import argparse
import copy
import logging
import os
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pydicom
from pydicom.filereader import read_partial
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.uid import generate_uid

module_logger = logging.getLogger(__name__)

# dcm2niix can only track up to this many slices (frames) per series
DCM2NIIX_MAX_FRAMES = 65535

# Dimensions that are always split out into separate DICOM files
SPLIT_ROLES = ("COMPLEX", "DOUBLE_SAMPLES")
# Also split out, only when a file would otherwise have too many frames
EXTRA_SPLIT_ROLE = "CYCLE"

# Dimensions that order the frames within a volume (inner-most loops)
SLICE_ROLES = ("SLICE_PACKAGE", "SLICE")

# Private block where each split file records where it came from, for the
# metadata stage: the original series number and the split indices
SPLIT_PRIVATE_GROUP = 0x0011
SPLIT_PRIVATE_CREATOR = "cfmm2bids split_dicom"
SPLIT_SOURCE_SERIES_ELEM = 0x01  # IS: SeriesNumber of the original series
SPLIT_DOUBLE_SAMPLE_ELEM = 0x02  # IS: double sample index (1-based)
SPLIT_CYCLE_ELEM = 0x03  # IS: cycle index (1-based), only when split by cycle

PER_FRAME_TAG = Tag(0x5200, 0x9230)  # PerFrameFunctionalGroupsSequence
PIXEL_DATA_TAG = Tag(0x7FE0, 0x0010)


@dataclass(frozen=True)
class DicomSource:
    """
    A DICOM file stored at byte ``offset`` inside ``path``.

    ``offset`` is 0 for a regular file. For a file inside an uncompressed tar
    it is the member's ``offset_data``, so frames can be read from the tar
    directly without extracting it.
    """

    path: Path
    offset: int = 0
    name: str = ""

    @property
    def label(self) -> str:
        return self.name or str(self.path)


def read_shared_header(fp):
    """
    Read a DICOM header up to, but not including, the per-frame sequence.

    This is fast even for series with hundreds of thousands of frames, and is
    enough to get NumberOfFrames and DimensionIndexSequence.
    """
    return read_partial(fp, stop_when=lambda tag, vr, length: tag == PER_FRAME_TAG)


def parse_dimension_organization(ds_header):
    """
    Parses DimensionIndexSequence (0020, 9222) to dynamically map each dimension index
    to a standardized semantic role.
    """
    dim_seq = getattr(ds_header, "DimensionIndexSequence", [])
    dim_map = []

    for i, item in enumerate(dim_seq):
        ptr = getattr(item, "DimensionIndexPointer", None)
        ptr_tuple = (ptr.group, ptr.element) if ptr is not None else (0, 0)
        label = str(getattr(item, "DimensionDescriptionLabel", "")).strip()
        label_up = label.upper()

        role = f"UNKNOWN_{i}"
        if ptr_tuple == (0x0008, 0x9208) or "COMPLEX" in label_up:
            role = "COMPLEX"
        elif ptr_tuple == (0x0018, 0x9045) or "COIL" in label_up:
            role = "COIL"
        elif ptr_tuple == (0x0018, 0x9117) or "DIFFUSION" in label_up:
            role = "DIFFUSION"
        elif ptr_tuple == (0x0018, 0x9082) or label_up == "ECHO":
            role = "ECHO"
        elif ptr_tuple == (0x0020, 0x9056) or "PACKAGE" in label_up:
            role = "SLICE_PACKAGE"
        elif ptr_tuple == (0x0020, 0x9057) or label_up == "SLICE":
            role = "SLICE"
        elif ptr_tuple == (0x0020, 0x9453):
            # (0020, 9453) FrameLabel is used by Bruker for both 'double samples' and 'CYCLE'
            if "CYCLE" in label_up:
                role = "CYCLE"
            elif "DOUBLE" in label_up or "SAMPLE" in label_up:
                role = "DOUBLE_SAMPLES"
            else:
                role = label_up if label_up else "FRAME_LABEL"
        else:
            if "CYCLE" in label_up:
                role = "CYCLE"
            elif "DOUBLE" in label_up:
                role = "DOUBLE_SAMPLES"

        dim_map.append(
            {
                "idx": i,
                "role": role,
                "label": label if label else role,
                "pointer": ptr_tuple,
            }
        )

    return dim_map


def needs_split(headers) -> str | None:
    """
    Decide whether a series is split before dcm2niix converts it.

    ``headers`` is the header of each file in the series (or a single header).
    Every complex series is split, so all complex data (DWI, MEGRE, ...) reach
    dcm2niix the same way: one series per complex component, with coil as the
    outer volume loop. Returns a short reason for complex series, else None.
    """
    if not isinstance(headers, list | tuple):
        headers = [headers]
    roles = {d["role"] for d in parse_dimension_organization(headers[0])}
    if "COMPLEX" not in roles:
        return None
    if "DOUBLE_SAMPLES" in roles:
        return "complex with double samples"
    if "CYCLE" in roles:
        return "complex with CYCLE dimension"
    n_frames = sum(int(getattr(h, "NumberOfFrames", 1)) for h in headers)
    if n_frames > DCM2NIIX_MAX_FRAMES:
        return f"complex with {n_frames} frames (> {DCM2NIIX_MAX_FRAMES})"
    return "complex"


def get_pixel_data_offset(fp, is_implicit_vr, is_little_endian):
    """
    Return the byte offset where raw PixelData values begin, starting from fp.tell().

    fp must be positioned at the (7FE0, 0010) PixelData tag, which is where
    pydicom leaves it after reading with stop_before_pixels=True.
    """
    endian = "<" if is_little_endian else ">"
    tag_bytes = fp.read(4)
    if len(tag_bytes) < 4:
        raise RuntimeError("Reached EOF before finding (7FE0, 0010) PixelData tag.")
    group, element = struct.unpack(f"{endian}HH", tag_bytes)
    if Tag(group, element) != PIXEL_DATA_TAG:
        raise RuntimeError(
            f"Expected PixelData tag (7FE0, 0010), found ({group:04X}, {element:04X})"
        )

    if is_implicit_vr:
        length = struct.unpack(f"{endian}L", fp.read(4))[0]
    else:
        vr = fp.read(2)
        if vr in (b"OB", b"OW", b"OF", b"OD", b"SQ", b"UN", b"UC", b"UR", b"UT"):
            fp.seek(2, os.SEEK_CUR)
            length = struct.unpack(f"{endian}L", fp.read(4))[0]
        else:
            length = struct.unpack(f"{endian}H", fp.read(2))[0]

    if length == 0xFFFFFFFF:
        raise RuntimeError("Encapsulated (compressed) PixelData is not supported.")

    return fp.tell()


def output_dim_order(dim_map, split_roles):
    """
    Order of dimensions (as indices into dim_map) for the output files.

    Split dimensions come first (they are all 1 in an output file), then COIL,
    CYCLE, any other dimension (e.g. ECHO), DIFFUSION, and finally SLICE_PACKAGE
    and SLICE. dcm2niix sorts frames by DimensionIndexValues in this order, so
    volumes are ordered with coil as the outer loop and diffusion as the inner
    loop.
    """

    def rank(d):
        role = d["role"]
        if role in split_roles:
            return 0
        if role == "COIL":
            return 1
        if role == "CYCLE":
            return 2
        if role == "DIFFUSION":
            return 4
        if role == "SLICE_PACKAGE":
            return 5
        if role == "SLICE":
            return 6
        return 3

    return [d["idx"] for d in sorted(dim_map, key=lambda d: (rank(d), d["idx"]))]


def index_bruker_file(source: DicomSource, file_idx: int):
    """Indexes all frames in a Bruker Enhanced DICOM using dynamic dimension mapping."""
    with open(source.path, "rb") as fp:
        fp.seek(source.offset)
        ds_header = pydicom.dcmread(fp, stop_before_pixels=True)

        transfer_syntax = ds_header.file_meta.TransferSyntaxUID
        if transfer_syntax.is_compressed:
            raise RuntimeError(
                f"{source.label}: compressed transfer syntax "
                f"{transfer_syntax.name} is not supported"
            )
        # Absolute offset in source.path, ready for np.memmap
        pixel_data_offset = get_pixel_data_offset(
            fp, transfer_syntax.is_implicit_VR, transfer_syntax.is_little_endian
        )

    n_frames = int(getattr(ds_header, "NumberOfFrames", 1))
    rows = int(ds_header.Rows)
    cols = int(ds_header.Columns)
    samples_per_pixel = int(getattr(ds_header, "SamplesPerPixel", 1))
    bits_alloc = int(ds_header.BitsAllocated)
    bytes_per_frame = rows * cols * samples_per_pixel * (bits_alloc // 8)

    dim_map = parse_dimension_organization(ds_header)
    role_to_idx = {d["role"]: d["idx"] for d in dim_map}

    # Extract and remove PerFrameFunctionalGroupsSequence for fast header copying later
    per_frame_seq = ds_header.PerFrameFunctionalGroupsSequence
    del ds_header.PerFrameFunctionalGroupsSequence

    if len(per_frame_seq) != n_frames:
        raise RuntimeError(
            f"Expected {n_frames} frame items in {source.label}, "
            f"found {len(per_frame_seq)}"
        )

    frames_meta = []
    for f_i, frame_item in enumerate(per_frame_seq):
        div_elem = frame_item.FrameContentSequence[0].DimensionIndexValues
        vals = [div_elem] if isinstance(div_elem, int) else [int(x) for x in div_elem]

        def get_dim_val(role, vals=vals):
            idx = role_to_idx.get(role)
            return vals[idx] if (idx is not None and idx < len(vals)) else None

        complex_idx = get_dim_val("COMPLEX")

        # Determine ComplexImageComponent (REAL / IMAGINARY / MAGNITUDE)
        comp_str = None
        if "MRImageFrameTypeSequence" in frame_item:
            mr_type_seq = frame_item.MRImageFrameTypeSequence[0]
            if "ComplexImageComponent" in mr_type_seq:
                comp_str = str(mr_type_seq.ComplexImageComponent).strip()

        if not comp_str and complex_idx is not None:
            comp_str = "REAL" if complex_idx == 1 else "IMAGINARY"

        frames_meta.append(
            {
                "file_idx": file_idx,
                "frame_idx": f_i,
                "frame_item": frame_item,
                "div": tuple(vals),
                "comp_str": comp_str,
                "double_sample_idx": get_dim_val("DOUBLE_SAMPLES"),
                "cycle_idx": get_dim_val("CYCLE"),
            }
        )

    return ds_header, frames_meta, dim_map, pixel_data_offset, bytes_per_frame


def group_frames(all_frames, split_by_cycle):
    """Group frames into output files by complex component, double sample (and cycle)."""
    groups = {}
    for f in all_frames:
        key = (f["comp_str"], f["double_sample_idx"])
        if split_by_cycle:
            key += (f["cycle_idx"],)
        groups.setdefault(key, []).append(f)
    return groups


def prepare_output_frames(flist, dim_map, split_roles):
    """
    Rewrite the frame metadata of one output file, and sort its frames.

    DimensionIndexValues are reordered to match output_dim_order (with split
    dimensions set to 1), frames are sorted by them, and TemporalPositionIndex
    is set to the volume number (1..n_volumes).
    """
    order = output_dim_order(dim_map, split_roles)
    roles = [dim_map[i]["role"] for i in order]
    volume_positions = [p for p, r in enumerate(roles) if r not in SLICE_ROLES]

    for f in flist:
        new_vals = [
            1 if role in split_roles else f["div"][i]
            for i, role in zip(order, roles, strict=True)
        ]
        f["sort_key"] = tuple(new_vals)
        f["frame_item"].FrameContentSequence[0].DimensionIndexValues = new_vals

    flist.sort(key=lambda f: f["sort_key"])

    volume_keys = [tuple(f["sort_key"][p] for p in volume_positions) for f in flist]
    volume_number = {k: n + 1 for n, k in enumerate(sorted(set(volume_keys)))}
    for f, k in zip(flist, volume_keys, strict=True):
        f["frame_item"].FrameContentSequence[0].TemporalPositionIndex = volume_number[k]

    return len(volume_number)


def write_split_dicom(out_path, base_header, selected_frames, pixel_memmaps):
    """Writes a standalone Enhanced DICOM file using standard pydicom serialization."""
    ds_out = copy.deepcopy(base_header)
    n_out = len(selected_frames)
    ds_out.NumberOfFrames = n_out

    ds_out.SeriesInstanceUID = generate_uid()
    ds_out.SOPInstanceUID = generate_uid()
    ds_out.file_meta.MediaStorageSOPInstanceUID = ds_out.SOPInstanceUID

    ds_out.PerFrameFunctionalGroupsSequence = Sequence(
        [f["frame_item"] for f in selected_frames]
    )

    ds_out.PixelData = b"".join(
        pixel_memmaps[f["file_idx"]][f["frame_idx"]].tobytes() for f in selected_frames
    )

    ds_out["PixelData"].VR = "OW" if ds_out.BitsAllocated > 8 else "OB"

    pydicom.dcmwrite(out_path, ds_out, enforce_file_format=True)


def split_bruker_dicoms(sources, out_dir, logger=None) -> list[Path]:
    """
    Split one Bruker Enhanced DICOM series by complex component and double sample,
    and also by cycle if a file would otherwise have too many frames.

    Parameters
    ----------
    sources : list of DicomSource or path-like
        The file(s) of a single series.
    out_dir : path-like
        Directory where the split files are written.
    logger : logging.Logger, optional

    Returns
    -------
    list of Path
        The written files.

    Raises
    ------
    ValueError
        If an output file would still have more frames than dcm2niix supports.
        Nothing is written in that case.
    """
    log = logger or module_logger
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = [
        s if isinstance(s, DicomSource) else DicomSource(Path(s)) for s in sources
    ]
    if not sources:
        raise ValueError("No DICOM files given to split")

    all_frames = []
    pixel_memmaps = []
    base_header = None
    dim_map = []

    for idx, source in enumerate(sources):
        log.info(f"Indexing {source.label}...")
        ds_hdr, frames, d_map, pix_offset, bpf = index_bruker_file(source, idx)
        if idx == 0:
            base_header = ds_hdr
            dim_map = d_map
        elif [d["role"] for d in d_map] != [d["role"] for d in dim_map]:
            raise ValueError(
                f"{source.label}: dimensions differ from the first file of the series"
            )
        all_frames.extend(frames)
        log.info(f"  -> Indexed {len(frames)} frames.")

        mmap = np.memmap(
            source.path,
            dtype=np.uint8,
            mode="r",
            offset=pix_offset,
            shape=(len(frames), bpf),
        )
        pixel_memmaps.append(mmap)

    # Summarize detected dimensions dynamically
    log.info("Detected Dimension Organization:")
    for d in dim_map:
        dim_idx = d["idx"]
        unique_vals = sorted({f["div"][dim_idx] for f in all_frames})
        ptr_str = f"({d['pointer'][0]:04X}, {d['pointer'][1]:04X})"
        log.info(
            f"  Dim {dim_idx}: Pointer={ptr_str}, Role={d['role']} ('{d['label']}') -> "
            f"{len(unique_vals)} unique values: {unique_vals[:10]}"
            f"{'...' if len(unique_vals) > 10 else ''}"
        )

    roles_present = {d["role"] for d in dim_map}
    has_complex = "COMPLEX" in roles_present or any(
        f["comp_str"] is not None for f in all_frames
    )
    has_ds = "DOUBLE_SAMPLES" in roles_present

    # Split by complex component and double sample; also by cycle if still too big
    split_roles = set(SPLIT_ROLES)
    groups = group_frames(all_frames, split_by_cycle=False)
    largest = max(len(v) for v in groups.values())
    if largest > DCM2NIIX_MAX_FRAMES and EXTRA_SPLIT_ROLE in roles_present:
        log.info(
            f"{largest} frames per file after splitting by complex component and "
            f"double sample (> {DCM2NIIX_MAX_FRAMES}); also splitting by cycle"
        )
        split_roles.add(EXTRA_SPLIT_ROLE)
        groups = group_frames(all_frames, split_by_cycle=True)
    split_by_cycle = EXTRA_SPLIT_ROLE in split_roles

    orig_desc = getattr(base_header, "SeriesDescription", "dMRI")
    orig_num = int(getattr(base_header, "SeriesNumber", 1))
    too_big = {k: len(v) for k, v in groups.items() if len(v) > DCM2NIIX_MAX_FRAMES}
    if too_big:
        raise ValueError(
            f"Series {orig_num} ({orig_desc}) still has more than "
            f"{DCM2NIIX_MAX_FRAMES} frames per file after splitting by "
            f"{', '.join(sorted(split_roles))}: {too_big}. "
            "dcm2niix cannot convert this."
        )

    # Reorder dimensions in the header to match the output frame order
    order = output_dim_order(dim_map, split_roles)
    base_header.DimensionIndexSequence = Sequence(
        [base_header.DimensionIndexSequence[i] for i in order]
    )
    orig_imgtypelist = list(base_header.ImageType) if "ImageType" in base_header else []

    written = []
    log.info(f"Splitting into {len(groups)} file(s)...")
    for idx, (key, flist) in enumerate(
        sorted(
            groups.items(),
            key=lambda x: tuple(v if v is not None else "" for v in x[0]),
        )
    ):
        comp_str, ds_idx = key[0], key[1]
        cycle_idx = key[2] if split_by_cycle else None
        n_volumes = prepare_output_frames(flist, dim_map, split_roles)

        # Dynamically build filename and SeriesDescription based on which dimensions exist
        name_parts = [f"mri_{orig_num}"]
        desc_parts = [orig_desc]

        if has_ds and ds_idx is not None:
            name_parts.append(f"ds{ds_idx}")
            desc_parts.append(f"ds{ds_idx}")
        if cycle_idx is not None:
            name_parts.append(f"cyc{cycle_idx}")
            desc_parts.append(f"cyc{cycle_idx}")
        if has_complex and comp_str:
            # Not added to the description: dcm2niix appends real/imaginary itself
            # because of the ImageType set below
            name_parts.append(comp_str.lower())

        if len(name_parts) == 1:
            name_parts.append("split")

        out_name = "_".join(name_parts) + ".dcm"
        out_path = out_dir / out_name

        hdr_copy = copy.deepcopy(base_header)
        hdr_copy.SeriesDescription = "_".join(desc_parts)
        hdr_copy.SeriesNumber = orig_num * 100 + idx + 1

        block = hdr_copy.private_block(
            SPLIT_PRIVATE_GROUP, SPLIT_PRIVATE_CREATOR, create=True
        )
        block.add_new(SPLIT_SOURCE_SERIES_ELEM, "IS", orig_num)
        if has_ds and ds_idx is not None:
            block.add_new(SPLIT_DOUBLE_SAMPLE_ELEM, "IS", int(ds_idx))
        if cycle_idx is not None:
            block.add_new(SPLIT_CYCLE_ELEM, "IS", int(cycle_idx))

        if has_complex and comp_str and len(orig_imgtypelist) >= 4:
            img_type = list(orig_imgtypelist)
            img_type[3] = comp_str
            hdr_copy.ImageType = img_type

        log.info(f"Writing {out_name} ({len(flist)} frames, {n_volumes} volumes)...")
        write_split_dicom(out_path, hdr_copy, flist, pixel_memmaps)
        written.append(out_path)

    log.info(f"Done! Output files located in: {out_dir}")
    return written


def main():
    parser = argparse.ArgumentParser(
        description="Split Bruker Enhanced DICOMs by complex component and double sample."
    )
    parser.add_argument(
        "input_dir", help="Directory containing the DICOM files of one series"
    )
    parser.add_argument("output_dir", help="Directory to save the split DICOM files")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    input_files = sorted(
        p
        for p in Path(args.input_dir).iterdir()
        if p.is_file() and p.suffix.lower() == ".dcm"
    )
    if not input_files:
        module_logger.error(f"No DICOM (.dcm) files found in {args.input_dir}")
        return

    split_bruker_dicoms(input_files, args.output_dir)


if __name__ == "__main__":
    main()
