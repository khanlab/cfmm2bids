"""Tests for lib.dicom_metadata, using synthetic Bruker enhanced DICOMs."""

import json
import tarfile

import nibabel as nib
import numpy as np
import pydicom
import pytest

from lib.dicom_metadata import (
    BRUKER_METHOD_TAG,
    add_session_metadata,
    get_array,
    parse_method,
    pulse_flip_angle,
)
from lib.tests.test_split_dicom import (
    COIL,
    COMPLEX,
    CYCLE,
    DIFFUSION,
    DOUBLE,
    ECHO,
    SLICE,
    make_enhanced_dicom,
    run_prep_script,
)

DWI_METHOD = """##$PVM_DwEffBval=( 3 )
5 1000 1000
##$PVM_DwDir=( 2, 3 )
1 0 0 0 1 0
##$PVM_DwBMat=( 3, 3, 3 )
0 0 0 0 0 0 0 0 5
1000 0 0 0 0 0 0 0 0
0 0 0 0 1000 0 0 0 0
##$PVM_NEchoImages=1
"""

MEGRE_METHOD = """##$EffectiveTE=( 2 )
2.5 5
##$PVM_NEchoImages=2
"""


def make_bruker_dicom(path, dims, method, series_number):
    make_enhanced_dicom(path, dims, series_number=series_number)
    ds = pydicom.dcmread(path)
    ds.Manufacturer = "Bruker BioSpin GmbH & Co. KG"
    ds.add_new(BRUKER_METHOD_TAG, "OB", method.encode())
    ds.save_as(path, enforce_file_format=True)
    return path


def make_tar(tmp_path, series):
    """series = {series number: (dims, method or None)}; None = not Bruker."""
    download_dir = tmp_path / "download"
    download_dir.mkdir()
    with tarfile.open(download_dir / "study.tar", "w") as tf:
        for sn, (dims, method) in series.items():
            path = tmp_path / f"{sn}.dcm"
            if method is None:
                make_enhanced_dicom(path, dims, series_number=sn)
            else:
                make_bruker_dicom(path, dims, method, sn)
            tf.add(path, arcname=f"Study/{sn}/{sn}.0001.dcm")
    return download_dir


def make_sidecar(session_dir, name, series_number, n_vols):
    """A converted file: JSON with SeriesNumber and a NIfTI with n_vols volumes."""
    folder = session_dir / ("dwi" if name.endswith("_dwi") else "anat")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps({"SeriesNumber": series_number}))
    nib.save(
        nib.Nifti1Image(np.zeros((2, 2, 2, n_vols), np.int16), np.eye(4)),
        folder / f"{name}.nii.gz",
    )
    return folder / name


def test_parse_method_and_run_length_tokens():
    method = parse_method(["##$A=( 3 )", "@2*(1.5) 4", "##$B=Yes"])
    assert get_array(method, "A") == [1.5, 1.5, 4.0]
    assert method["B"] == "Yes"


def test_split_complex_dwi(tmp_path):
    """Prepdicom stage split, then metadata matched by SeriesNumber, not file name."""
    dims = [(COMPLEX, 2), (COIL, 2), (DIFFUSION, 3), (DOUBLE, 2), (SLICE, 4)]
    download_dir = make_tar(tmp_path, {250002: (dims, DWI_METHOD)})
    prepdicom_dir = tmp_path / "prepdicom"
    run_prep_script(download_dir, prepdicom_dir)

    session = tmp_path / "bids"
    # ds1/ds2 real are the 3rd/4th split files; coils x diffusion = 6 volumes
    make_sidecar(session, "sub-1_acq-anything1_dwi", 25000203, n_vols=6)
    prefix = make_sidecar(session, "sub-1_acq-anything2_dwi", 25000204, n_vols=6)
    entries = add_session_metadata(session, [prepdicom_dir / "study.tar"])

    assert all(e["status"] == "updated" and not e["warnings"] for e in entries)
    sidecar = json.loads(prefix.with_suffix(".json").read_text())
    assert sidecar["NumberOfCoils"] == 2
    assert sidecar["VolumeLoopOrder"] == ["COIL", "DIFFUSION"]
    assert sidecar["VolumeLoopSizes"] == [2, 3]
    assert sidecar["SourceSeriesNumber"] == 250002
    assert sidecar["DoubleSampleIndex"] == 2
    assert "EchoTimes" not in sidecar

    # b0 inserted, then repeated per coil (directions are the inner loop)
    bval = prefix.with_suffix(".bval").read_text().split()
    assert bval == ["5", "1000", "1000"] * 2
    bvec = [r.split() for r in prefix.with_suffix(".bvec").read_text().splitlines()]
    assert len(bvec) == 3 and all(len(r) == 6 for r in bvec)
    assert [float(bvec[0][1]), float(bvec[1][2])] == [1.0, 1.0]
    bmat = prefix.with_suffix(".bmat").read_text().splitlines()
    assert len(bmat) == 9 and all(len(r.split()) == 6 for r in bmat)


def test_overwritten_double_sample_is_an_error(tmp_path):
    """Same file name for both double samples: only the last one is left."""
    dims = [(COMPLEX, 2), (COIL, 2), (DIFFUSION, 3), (DOUBLE, 2), (SLICE, 4)]
    download_dir = make_tar(tmp_path, {250002: (dims, DWI_METHOD)})
    prepdicom_dir = tmp_path / "prepdicom"
    run_prep_script(download_dir, prepdicom_dir)

    session = tmp_path / "bids"
    # Both parts converted, but only ds2 of the real part
    make_sidecar(session, "sub-1_acq-x_part-real_dwi", 25000204, n_vols=6)
    make_sidecar(session, "sub-1_acq-xDS1_part-imag_dwi", 25000201, n_vols=6)
    make_sidecar(session, "sub-1_acq-xDS2_part-imag_dwi", 25000202, n_vols=6)
    with pytest.raises(
        ValueError, match=r"(?s)series 250002 \(REAL.*\[1, 2\].*\[2\].*\{item\}"
    ):
        add_session_metadata(session, [prepdicom_dir / "study.tar"])


def test_megre_echo_times(tmp_path):
    dims = [(COIL, 2), (ECHO, 2), (SLICE, 3)]
    download_dir = make_tar(tmp_path, {170001: (dims, MEGRE_METHOD)})
    session = tmp_path / "bids"
    prefix = make_sidecar(session, "sub-1_MEGRE", 170001, n_vols=4)
    add_session_metadata(session, list(download_dir.glob("*.tar")))
    sidecar = json.loads(prefix.with_suffix(".json").read_text())
    assert sidecar["EchoTimes"] == [0.0025, 0.005]
    assert sidecar["NumberOfEchoes"] == 2
    assert sidecar["NumberOfCoils"] == 2
    assert sidecar["SourceSeriesNumber"] == 170001
    assert "DoubleSampleIndex" not in sidecar


def test_other_dicoms_left_unchanged(tmp_path):
    download_dir = make_tar(tmp_path, {30001: ([(SLICE, 3)], None)})
    session = tmp_path / "bids"
    prefix = make_sidecar(session, "sub-1_T1w", 30001, n_vols=1)
    entries = add_session_metadata(session, list(download_dir.glob("*.tar")))
    assert entries[0]["status"] == "not Bruker enhanced"
    assert json.loads(prefix.with_suffix(".json").read_text()) == {
        "SeriesNumber": 30001
    }


def test_volumes_split_by_heuristic_is_a_note(tmp_path):
    """e.g. MT on/off split into two files: loops do not match, without coils."""
    download_dir = make_tar(
        tmp_path, {140001: ([(ECHO, 2), (SLICE, 3)], "##$PVM_NEchoImages=1")}
    )
    session = tmp_path / "bids"
    make_sidecar(session, "sub-1_mt-off_MTS", 140001, n_vols=1)
    entries = add_session_metadata(session, list(download_dir.glob("*.tar")))
    assert entries[0]["status"] == "updated"
    assert not entries[0]["warnings"]
    assert "do not match" in entries[0]["notes"][0]


MP2RAGE_METHOD = """##$MPRAGE_InversionTime=( 2 )
800 2700
##$MPRAGE_FlipAngle=( 2 )
7 6
##$PVM_RepetitionTime=6000
##$EchoRepTime=10
##$PVM_FrqRef=( 8 )
@8*(638.7)
##$PVM_Matrix=( 3 )
4 4 4
"""


def test_mp2rage_4d_then_split_volumes(tmp_path):
    """Both inversions in one 4D file: per-inversion lists, then split by the fix."""
    from lib.bids_fixes import split_volumes

    download_dir = make_tar(
        tmp_path, {120001: ([(CYCLE, 2), (SLICE, 3)], MP2RAGE_METHOD)}
    )
    session = tmp_path / "bids"
    prefix = make_sidecar(session, "sub-1_MP2RAGE", 120001, n_vols=2)
    entries = add_session_metadata(session, list(download_dir.glob("*.tar")))
    assert not entries[0]["warnings"]
    sidecar = json.loads(prefix.with_suffix(".json").read_text())
    assert sidecar["InversionTime"] == [0.8, 2.7]
    assert sidecar["FlipAngle"] == [7, 6]
    assert sidecar["RepetitionTimePreparation"] == 6
    assert sidecar["VolumeLoopSizes"] == [2]
    assert "NumberOfCoils" not in sidecar  # no separate coil images

    split_volumes(
        prefix.with_suffix(".nii.gz"),
        {
            "per_volume_keys": ["InversionTime", "FlipAngle"],
            "volumes": [
                {"suffix": "inv-1_part-mag_MP2RAGE"},
                {"suffix": "inv-2_part-mag_MP2RAGE"},
            ],
        },
    )
    anat = session / "anat"
    assert sorted(p.name for p in anat.iterdir()) == [
        "sub-1_inv-1_part-mag_MP2RAGE.json",
        "sub-1_inv-1_part-mag_MP2RAGE.nii.gz",
        "sub-1_inv-2_part-mag_MP2RAGE.json",
        "sub-1_inv-2_part-mag_MP2RAGE.nii.gz",
    ]
    inv2 = json.loads((anat / "sub-1_inv-2_part-mag_MP2RAGE.json").read_text())
    assert inv2["InversionTime"] == 2.7 and inv2["FlipAngle"] == 6
    assert inv2["RepetitionTimePreparation"] == 6
    assert "VolumeLoopSizes" not in inv2 and "VolumeLoopOrder" not in inv2


DREAM_METHOD = """##$SteamPulse=(1.0800000000000001, 5000, 60, No, 3, 5400, 0.1794,
0.1794, 0, 50, 0.3157, <hermite.exc>)
##$PVM_FrqRef=( 8 )
650.24 650.24 650.24 650.24 650.24 650.24 650.24 650.24
"""


def test_pulse_flip_angle():
    method = parse_method(DREAM_METHOD.splitlines())
    assert pulse_flip_angle(method, "SteamPulse") == 60
    assert pulse_flip_angle(method, "ExcPulse1") is None
    assert pulse_flip_angle({"SteamPulse": "(1, 2)"}, "SteamPulse") is None


def test_dream_stimulated_echo_flip_angle(tmp_path):
    download_dir = make_tar(
        tmp_path,
        {
            70002: ([(SLICE, 3)], DREAM_METHOD),
            70001: ([(SLICE, 3)], DREAM_METHOD),
            80002: ([(SLICE, 3)], "##$PVM_FrqRef=( 1 )\n650.24\n"),
        },
    )
    session = tmp_path / "bids"
    raw = make_sidecar(session, "sub-1_acq-dream_TB1DREAM", 70002, n_vols=1)
    b1map = make_sidecar(session, "sub-1_acq-dream_TB1map", 70001, n_vols=1)
    no_pulse = make_sidecar(session, "sub-1_acq-dream_flip-2_TB1DREAM", 80002, 1)
    qc = add_session_metadata(session, list(download_dir.glob("*.tar")))
    assert (
        json.loads(raw.with_suffix(".json").read_text())["StimulatedEchoFlipAngle"]
        == 60
    )
    assert "StimulatedEchoFlipAngle" not in json.loads(
        b1map.with_suffix(".json").read_text()
    )
    assert "StimulatedEchoFlipAngle" not in json.loads(
        no_pulse.with_suffix(".json").read_text()
    )
    assert "SteamPulse flip angle" in json.dumps(qc)


def test_mp2rage_split_by_heuristic(tmp_path):
    download_dir = make_tar(tmp_path, {120001: ([(SLICE, 3)], MP2RAGE_METHOD)})
    session = tmp_path / "bids"
    prefix = make_sidecar(session, "sub-1_inv-2_part-mag_MP2RAGE", 120001, n_vols=1)
    add_session_metadata(session, list(download_dir.glob("*.tar")))
    sidecar = json.loads(prefix.with_suffix(".json").read_text())
    assert sidecar["InversionTime"] == 2.7 and sidecar["FlipAngle"] == 6
