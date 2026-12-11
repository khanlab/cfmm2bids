"""Tests for lib.split_dicom and the prep_dicoms script, using synthetic DICOMs."""

import itertools
import runpy
import tarfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pydicom
import pytest
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.sequence import Sequence
from pydicom.tag import Tag
from pydicom.uid import ExplicitVRLittleEndian, generate_uid

from lib import split_dicom
from lib.split_dicom import (
    DicomSource,
    needs_split,
    read_shared_header,
    split_bruker_dicoms,
)
from lib.utils import find_tar_files

ENHANCED_MR = "1.2.840.10008.5.1.4.1.1.4.1"
ROWS, COLS = 4, 3

# (pointer, functional group pointer, label) for Bruker-style dimensions
COMPLEX = (Tag(0x0008, 0x9208), Tag(0x0018, 0x9226), "COMPLEX")
COIL = (Tag(0x0018, 0x9045), Tag(0x0018, 0x9042), "COIL")
DIFFUSION = (Tag(0x0018, 0x9117), None, "diffusion")
CYCLE = (Tag(0x0020, 0x9453), Tag(0x0020, 0x9111), "CYCLE")
DOUBLE = (Tag(0x0020, 0x9453), Tag(0x0020, 0x9111), "double samples")
ECHO = (Tag(0x0018, 0x9082), Tag(0x0018, 0x9114), "ECHO")
PACKAGE = (Tag(0x0020, 0x9056), Tag(0x0020, 0x9111), "SLICE PACKAGE")
SLICE = (Tag(0x0020, 0x9057), Tag(0x0020, 0x9111), "SLICE")


def make_header(dims, series_number=250002, description="Diff3D"):
    """Header with DimensionIndexSequence for dims = [(dim, size), ...]."""
    ds = Dataset()
    ds.file_meta = FileMetaDataset()
    ds.file_meta.TransferSyntaxUID = ExplicitVRLittleEndian
    ds.file_meta.MediaStorageSOPClassUID = ENHANCED_MR
    ds.file_meta.MediaStorageSOPInstanceUID = generate_uid()
    ds.SOPClassUID = ENHANCED_MR
    ds.SOPInstanceUID = ds.file_meta.MediaStorageSOPInstanceUID
    ds.SeriesInstanceUID = generate_uid()
    ds.SeriesNumber = series_number
    ds.SeriesDescription = description
    ds.ImageType = ["ORIGINAL", "PRIMARY", "DIFFUSION", "NONE"]
    ds.NumberOfFrames = int(np.prod([size for _, size in dims]))
    items = []
    for (ptr, fg_ptr, label), _ in dims:
        item = Dataset()
        item.DimensionIndexPointer = ptr
        if fg_ptr is not None:
            item.FunctionalGroupPointer = fg_ptr
        item.DimensionDescriptionLabel = label
        items.append(item)
    ds.DimensionIndexSequence = Sequence(items)
    return ds


def make_enhanced_dicom(path, dims, **kwargs):
    """
    Write a synthetic enhanced DICOM. Frames follow dims order (first is outermost).
    Every pixel of frame i has value i, so frames can be traced after splitting.
    """
    ds = make_header(dims, **kwargs)
    ds.Rows, ds.Columns = ROWS, COLS
    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.BitsAllocated = ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 0

    labels = [dim[2] for dim, _ in dims]
    frames = []
    for vals in itertools.product(*[range(1, size + 1) for _, size in dims]):
        item = Dataset()
        content = Dataset()
        content.DimensionIndexValues = list(vals)
        item.FrameContentSequence = Sequence([content])
        if "COMPLEX" in labels:
            frame_type = Dataset()
            frame_type.ComplexImageComponent = (
                "REAL" if vals[labels.index("COMPLEX")] == 1 else "IMAGINARY"
            )
            item.MRImageFrameTypeSequence = Sequence([frame_type])
        frames.append(item)
    ds.PerFrameFunctionalGroupsSequence = Sequence(frames)

    pixels = np.repeat(np.arange(len(frames), dtype=np.uint16), ROWS * COLS)
    ds.PixelData = pixels.tobytes()
    ds["PixelData"].VR = "OW"
    pydicom.dcmwrite(path, ds, enforce_file_format=True)
    return path


def frame_values(ds):
    """The source frame index stored in each frame of a written file."""
    pixels = np.frombuffer(ds.PixelData, dtype=np.uint16)
    return pixels.reshape(int(ds.NumberOfFrames), ROWS * COLS)[:, 0].tolist()


def tpi_values(ds):
    return [
        int(f.FrameContentSequence[0].TemporalPositionIndex)
        for f in ds.PerFrameFunctionalGroupsSequence
    ]


def div_values(ds):
    return [
        list(f.FrameContentSequence[0].DimensionIndexValues)
        for f in ds.PerFrameFunctionalGroupsSequence
    ]


class TestNeedsSplit:
    def test_magnitude_dwi_is_not_split(self):
        assert needs_split(make_header([(DIFFUSION, 360), (SLICE, 200)])) is None

    def test_complex_megre_is_split(self):
        header = make_header([(COMPLEX, 2), (COIL, 2), (ECHO, 25), (SLICE, 66)])
        assert needs_split(header) == "complex"

    def test_complex_double_samples_is_split(self):
        header = make_header([(COMPLEX, 2), (COIL, 2), (DOUBLE, 2), (SLICE, 66)])
        assert "double samples" in needs_split(header)

    def test_double_samples_with_cycle_is_split(self):
        # Both use the FrameLabel pointer and are told apart by their labels
        header = make_header(
            [(COMPLEX, 2), (COIL, 2), (CYCLE, 5), (DOUBLE, 2), (SLICE, 66)]
        )
        assert "double samples" in needs_split(header)

    def test_complex_too_many_frames_is_split(self):
        header = make_header([(COMPLEX, 2), (COIL, 2), (DIFFUSION, 360), (SLICE, 66)])
        assert "95040 frames" in needs_split(header)

    def test_complex_cycle_is_split(self):
        # dcm2niix takes the number of cycles as the number of volumes
        header = make_header([(COMPLEX, 2), (CYCLE, 3), (DIFFUSION, 224), (SLICE, 40)])
        assert "CYCLE" in needs_split(header)

    def test_frames_summed_across_files_of_series(self):
        dims = [(COMPLEX, 2), (COIL, 2), (DIFFUSION, 360), (SLICE, 66)]
        part1, part2 = make_header(dims), make_header(dims)
        part1.NumberOfFrames, part2.NumberOfFrames = 40000, 30000
        assert needs_split(part1) == "complex"
        assert needs_split(part2) == "complex"
        assert "70000 frames" in needs_split([part1, part2])

    def test_magnitude_too_many_frames_is_not_split(self):
        assert needs_split(make_header([(DIFFUSION, 1000), (SLICE, 100)])) is None


def test_read_shared_header_stops_before_frames(tmp_path):
    path = make_enhanced_dicom(
        tmp_path / "in.dcm", [(COMPLEX, 2), (DOUBLE, 2), (SLICE, 3)]
    )
    with open(path, "rb") as fp:
        header = read_shared_header(fp)
    assert header.NumberOfFrames == 12
    assert len(header.DimensionIndexSequence) == 3
    assert "PerFrameFunctionalGroupsSequence" not in header


class TestSplit:
    dims = [(COMPLEX, 2), (COIL, 2), (DIFFUSION, 3), (DOUBLE, 2), (SLICE, 4)]
    n_per_file = 2 * 3 * 4  # coils x diffusion x slices

    def check_outputs(self, written, src):
        assert [p.name for p in written] == [
            "mri_250002_ds1_imaginary.dcm",
            "mri_250002_ds2_imaginary.dcm",
            "mri_250002_ds1_real.dcm",
            "mri_250002_ds2_real.dcm",
        ]
        src_div = div_values(pydicom.dcmread(src))
        outputs = [pydicom.dcmread(p) for p in written]
        assert len({o.SeriesInstanceUID for o in outputs}) == 4
        assert [o.SeriesNumber for o in outputs] == [
            25000201,
            25000202,
            25000203,
            25000204,
        ]

        for out, (ds_idx, comp) in zip(
            outputs,
            [(1, "IMAGINARY"), (2, "IMAGINARY"), (1, "REAL"), (2, "REAL")],
            strict=True,
        ):
            assert out.NumberOfFrames == self.n_per_file
            assert out.SeriesDescription == f"Diff3D_ds{ds_idx}"
            assert out.ImageType[3] == comp
            # Where the file came from, for the metadata stage
            block = out.private_block(
                split_dicom.SPLIT_PRIVATE_GROUP, split_dicom.SPLIT_PRIVATE_CREATOR
            )
            assert block[split_dicom.SPLIT_SOURCE_SERIES_ELEM].value == 250002
            assert block[split_dicom.SPLIT_DOUBLE_SAMPLE_ELEM].value == ds_idx
            assert split_dicom.SPLIT_CYCLE_ELEM not in block
            # Each frame comes from the right complex component / double sample
            complex_idx = 1 if comp == "REAL" else 2
            for value in frame_values(out):
                assert src_div[value][0] == complex_idx
                assert src_div[value][3] == ds_idx
            # Split dimensions moved first; coils kept together, coil outermost,
            # then diffusion, then slice
            labels = [d.DimensionDescriptionLabel for d in out.DimensionIndexSequence]
            assert labels == ["COMPLEX", "double samples", "COIL", "diffusion", "SLICE"]
            expected = [
                [1, 1, coil, diff, sl]
                for coil, diff, sl in itertools.product(
                    range(1, 3), range(1, 4), range(1, 5)
                )
            ]
            assert div_values(out) == expected
            # TemporalPositionIndex is the volume number (coil x diffusion)
            assert tpi_values(out) == [v for v in range(1, 7) for _ in range(4)]

    def test_split_file(self, tmp_path):
        src = make_enhanced_dicom(tmp_path / "in.dcm", self.dims)
        written = split_bruker_dicoms([src], tmp_path / "out")
        self.check_outputs(written, src)

    def test_split_from_inside_tar(self, tmp_path):
        src = make_enhanced_dicom(tmp_path / "in.dcm", self.dims)
        tar_path = tmp_path / "study.tar"
        with tarfile.open(tar_path, "w") as tf:
            tf.add(tmp_path / "in.dcm", arcname="a/b/250002/in.dcm")
        with tarfile.open(tar_path) as tf:
            member = tf.getmember("a/b/250002/in.dcm")
        source = DicomSource(tar_path, member.offset_data, member.name)
        written = split_bruker_dicoms([source], tmp_path / "out")
        self.check_outputs(written, src)

    def test_cycle_moved_outside_diffusion(self, tmp_path):
        dims = [(COMPLEX, 2), (DIFFUSION, 3), (CYCLE, 2), (SLICE, 2)]
        src = make_enhanced_dicom(tmp_path / "in.dcm", dims)
        written = split_bruker_dicoms([src], tmp_path / "out")
        out = pydicom.dcmread(written[1])  # real (imaginary sorts first)
        labels = [d.DimensionDescriptionLabel for d in out.DimensionIndexSequence]
        assert labels == ["COMPLEX", "CYCLE", "diffusion", "SLICE"]
        # Values reordered to match: cycle outer, diffusion inner
        assert div_values(out) == [
            [1, cyc, diff, sl]
            for cyc, diff, sl in itertools.product(
                range(1, 3), range(1, 4), range(1, 3)
            )
        ]

    def test_coil_cycle_diffusion_order(self, tmp_path):
        # Coil written after cycle and diffusion in the source header
        dims = [(COMPLEX, 2), (CYCLE, 2), (DIFFUSION, 3), (COIL, 2), (SLICE, 2)]
        src = make_enhanced_dicom(tmp_path / "in.dcm", dims)
        written = split_bruker_dicoms([src], tmp_path / "out")
        out = pydicom.dcmread(written[1])
        labels = [d.DimensionDescriptionLabel for d in out.DimensionIndexSequence]
        assert labels == ["COMPLEX", "COIL", "CYCLE", "diffusion", "SLICE"]
        expected = list(
            itertools.product([1], range(1, 3), range(1, 3), range(1, 4), range(1, 3))
        )
        assert [tuple(v) for v in div_values(out)] == expected
        assert tpi_values(out) == [v for v in range(1, 13) for _ in range(2)]
        # Pixel data follows the same order
        src_div = div_values(pydicom.dcmread(src))
        assert [
            (src_div[v][3], src_div[v][1], src_div[v][2], src_div[v][4])
            for v in frame_values(out)
        ] == [e[1:] for e in expected]

    def test_megre_coil_echo_order(self, tmp_path):
        # Complex MEGRE: echo stays inside coil, as for diffusion
        dims = [(COMPLEX, 2), (ECHO, 3), (COIL, 2), (SLICE, 2)]
        src = make_enhanced_dicom(tmp_path / "in.dcm", dims)
        written = split_bruker_dicoms([src], tmp_path / "out")
        assert [p.name for p in written] == [
            "mri_250002_imaginary.dcm",
            "mri_250002_real.dcm",
        ]
        out = pydicom.dcmread(written[1])
        labels = [d.DimensionDescriptionLabel for d in out.DimensionIndexSequence]
        assert labels == ["COMPLEX", "COIL", "ECHO", "SLICE"]
        assert [tuple(v) for v in div_values(out)] == list(
            itertools.product([1], range(1, 3), range(1, 4), range(1, 3))
        )
        assert tpi_values(out) == [v for v in range(1, 7) for _ in range(2)]

    def test_split_by_cycle_when_still_too_big(self, tmp_path, monkeypatch):
        dims = [(COMPLEX, 2), (COIL, 2), (CYCLE, 2), (DIFFUSION, 3), (SLICE, 2)]
        # 24 frames per complex component; allow only 12 per file
        monkeypatch.setattr(split_dicom, "DCM2NIIX_MAX_FRAMES", 12)
        src = make_enhanced_dicom(tmp_path / "in.dcm", dims)
        written = split_bruker_dicoms([src], tmp_path / "out")
        assert [p.name for p in written] == [
            "mri_250002_cyc1_imaginary.dcm",
            "mri_250002_cyc2_imaginary.dcm",
            "mri_250002_cyc1_real.dcm",
            "mri_250002_cyc2_real.dcm",
        ]
        src_div = div_values(pydicom.dcmread(src))
        out = pydicom.dcmread(written[3])  # real, cycle 2
        assert out.SeriesDescription == "Diff3D_cyc2"
        labels = [d.DimensionDescriptionLabel for d in out.DimensionIndexSequence]
        assert labels == ["COMPLEX", "CYCLE", "COIL", "diffusion", "SLICE"]
        assert div_values(out) == [
            [1, 1, coil, diff, sl]
            for coil, diff, sl in itertools.product(
                range(1, 3), range(1, 4), range(1, 3)
            )
        ]
        assert {(src_div[v][0], src_div[v][2]) for v in frame_values(out)} == {(1, 2)}
        assert tpi_values(out) == [v for v in range(1, 7) for _ in range(2)]

    def test_too_many_frames_after_split_raises(self, tmp_path, monkeypatch):
        monkeypatch.setattr(split_dicom, "DCM2NIIX_MAX_FRAMES", self.n_per_file - 1)
        src = make_enhanced_dicom(tmp_path / "in.dcm", self.dims)
        with pytest.raises(ValueError, match="dcm2niix cannot convert"):
            split_bruker_dicoms([src], tmp_path / "out")
        assert list((tmp_path / "out").iterdir()) == []


def run_prep_script(in_dir, out_dir):
    snakemake = SimpleNamespace(
        input=SimpleNamespace(dicoms_dir=str(in_dir)),
        output=SimpleNamespace(dicoms_dir=str(out_dir)),
        log=[],
    )
    runpy.run_path(
        str(Path("workflow/scripts/prep_dicoms.py")),
        init_globals={"snakemake": snakemake},
    )


def make_study_tar(tmp_path, series):
    """series = {folder name: dims}; returns the download-stage directory."""
    src_dir = tmp_path / "src"
    src_dir.mkdir()
    download_dir = tmp_path / "download"
    download_dir.mkdir()
    tar_path = download_dir / "study.tar"
    with tarfile.open(tar_path, "w") as tf:
        for folder, dims in series.items():
            path = make_enhanced_dicom(
                src_dir / f"{folder}.dcm", dims, series_number=int(folder)
            )
            tf.add(path, arcname=f"Study/{folder}/{folder}.0001.dcm")
    return download_dir


class TestPrepScript:
    def test_splits_series_and_keeps_others(self, tmp_path):
        download_dir = make_study_tar(
            tmp_path,
            {
                "210001": [(SLICE, 3)],
                "210003": [(COMPLEX, 2), (COIL, 2), (DOUBLE, 2), (SLICE, 3)],
                "170005": [(COMPLEX, 2), (COIL, 2), (ECHO, 2), (SLICE, 3)],
            },
        )
        out_dir = tmp_path / "prepdicom"
        run_prep_script(download_dir, out_dir)

        out_tar = out_dir / "study.tar"
        assert out_tar.is_file() and not out_tar.is_symlink()
        with tarfile.open(out_tar) as tf:
            names = tf.getnames()
            assert names == [
                "Study/210001/210001.0001.dcm",
                "Study/210003/mri_210003_ds1_imaginary.dcm",
                "Study/210003/mri_210003_ds2_imaginary.dcm",
                "Study/210003/mri_210003_ds1_real.dcm",
                "Study/210003/mri_210003_ds2_real.dcm",
                "Study/170005/mri_170005_imaginary.dcm",
                "Study/170005/mri_170005_real.dcm",
            ]
            # Unsplit series are copied unchanged
            with tarfile.open(download_dir / "study.tar") as orig:
                for name in [names[0]]:
                    assert tf.extractfile(name).read() == orig.extractfile(name).read()
        assert not any(p.name.startswith(".work") for p in out_dir.iterdir())
        # Later stages use the prepdicom tar in place of the downloaded one
        assert find_tar_files(download_dir, out_dir) == [out_tar]

    def test_nothing_written_when_nothing_to_split(self, tmp_path):
        download_dir = make_study_tar(
            tmp_path,
            {"170001": [(ECHO, 2), (SLICE, 3)]},  # magnitude MEGRE
        )
        out_dir = tmp_path / "prepdicom"
        run_prep_script(download_dir, out_dir)
        assert out_dir.is_dir() and not any(out_dir.iterdir())
        # Later stages use the downloaded tar
        assert find_tar_files(download_dir, out_dir) == [download_dir / "study.tar"]
