"""Tests for the recon stage script (workflow/scripts/recon_combine.py)."""

import json
import runpy
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

SCRIPTS = Path(__file__).parent.parent.parent / "scripts"
SHAPE = (24, 24, 12)
# COIL outer, DIFFUSION inner (as written by the heudiconv hook)
LOOPS = (["COIL", "CYCLE", "DIFFUSION"], [2, 2, 3])
QUAD = "QUAD COIL"


class _NS(types.SimpleNamespace):
    def keys(self):
        return vars(self).keys()


def volume_scale(cyc, diff):
    """Signal scale identifying each (cycle, diffusion) volume."""
    return 1 + 2 * cyc + 0.5 * diff


def write_series(dwi_dir, name, coil=QUAD, n_coils=2, with_imag=True, seed=0):
    """Write a part-real/part-imag DWI pair with 2 coils, plus side files."""
    rng = np.random.default_rng(seed)
    order, sizes = LOOPS
    obj = np.zeros(SHAPE)
    obj[6:18, 6:18, 3:9] = 1.0
    phase = np.exp(1j * np.array([0.0, 1.2])[:n_coils])  # quad coil: constant phase
    vols = []
    for c in range(n_coils):
        for cyc in range(sizes[1]):
            for diff in range(sizes[2]):
                vols.append(100 * volume_scale(cyc, diff) * obj * phase[c])
    data = np.stack(vols, axis=-1)
    data = data + 2 * (
        rng.standard_normal(data.shape) + 1j * rng.standard_normal(data.shape)
    )
    n_vols = data.shape[-1]
    sidecar = {
        "NumberOfCoils": n_coils,
        "VolumeLoopOrder": order,
        "VolumeLoopSizes": [n_coils, *sizes[1:]],
        "CoilString": coil,
        "MRAcquisitionType": "3D",
    }
    parts = [("real", data.real)] + ([("imag", data.imag)] if with_imag else [])
    for part, values in parts:
        base = dwi_dir / f"{name}_part-{part}_dwi"
        img = nib.Nifti1Image(np.round(values).astype(np.int16), np.eye(4))
        nib.save(img, f"{base}.nii.gz")
        Path(f"{base}.json").write_text(json.dumps(sidecar))
        Path(f"{base}.bval").write_text(" ".join(str(v) for v in range(n_vols)) + " \n")
        Path(f"{base}.shp0").write_text("1 2 3\n")


def run_recon(in_dir, out_root, quad_coils=(QUAD,)):
    out = out_root / "bids-staging/sub-01/ses-1"
    qc = out_root / "qc/sub-01/ses-1"
    sm = types.SimpleNamespace(
        input=_NS(bids_subj_dir=str(in_dir)),
        output=_NS(
            bids_subj_dir=str(out),
            qc_figs=str(qc / "figs"),
            qc_summary=str(qc / "sub-01_ses-1_recon.json"),
        ),
        params=_NS(coil_combine=True, dsamp_combine=False, quad_coils=list(quad_coils)),
        wildcards=_NS(subject="01", session="1"),
        log=[],
    )
    runpy.run_path(str(SCRIPTS / "recon_combine.py"), init_globals={"snakemake": sm})
    return out, json.loads((qc / "sub-01_ses-1_recon.json").read_text())


@pytest.fixture
def session(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    (in_dir / "anat").mkdir()
    write_series(in_dir / "dwi", "sub-01_ses-1_acq-a")
    # Not reconned: no separate coils
    nib.save(
        nib.Nifti1Image(np.zeros(SHAPE, dtype=np.int16), np.eye(4)),
        in_dir / "anat/sub-01_ses-1_T2w.nii.gz",
    )
    (in_dir / "anat/sub-01_ses-1_T2w.json").write_text(json.dumps({"NumberOfCoils": 1}))
    return in_dir


def test_combines_coils_and_keeps_volume_order(session, tmp_path):
    out, summary = run_recon(session, tmp_path / "out")
    base = out / "dwi/sub-01_ses-1_acq-a_part-real_dwi"
    real = nib.load(f"{base}.nii.gz")
    imag = nib.load(str(base).replace("part-real", "part-imag") + ".nii.gz")
    assert real.shape == (*SHAPE, 6)
    assert real.get_data_dtype() == np.float32

    # Volumes stay ordered cycle (outer), diffusion (inner)
    combined = np.abs(real.get_fdata() + 1j * imag.get_fdata())
    signal = combined[6:18, 6:18, 3:9].mean(axis=(0, 1, 2))
    expected = [volume_scale(c, d) for c in range(2) for d in range(3)]
    np.testing.assert_allclose(
        signal / signal[0], np.array(expected) / expected[0], rtol=0.02
    )

    sidecar = json.loads(Path(f"{base}.json").read_text())
    assert sidecar["NumberOfCoils"] == 1
    assert sidecar["VolumeLoopOrder"] == ["CYCLE", "DIFFUSION"]
    assert sidecar["VolumeLoopSizes"] == [2, 3]
    assert sidecar["CoilCombination"]["CombineType"] == 1
    # Per-volume files trimmed to the first coil's block; others copied
    assert Path(f"{base}.bval").read_text().split() == ["0", "1", "2", "3", "4", "5"]
    assert Path(f"{base}.shp0").read_text() == "1 2 3\n"

    # Only reconned series are written
    assert not (out / "anat").exists()
    [entry] = summary["series"]
    assert entry["status"] == "combined"
    assert (tmp_path / "out/qc/sub-01/ses-1" / entry["figure"]).is_file()


def test_unknown_coil_uses_combinetype_2(session, tmp_path):
    _, summary = run_recon(session, tmp_path / "out", quad_coils=[])
    [entry] = summary["series"]
    assert entry["status"] == "combined"
    assert entry["combine_type"] == 2
    assert not entry["quad_coil_listed"]


def test_missing_imag_is_skipped(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    write_series(in_dir / "dwi", "sub-01_ses-1_acq-a", with_imag=False)
    out, summary = run_recon(in_dir, tmp_path / "out")
    [entry] = summary["series"]
    assert entry["status"] == "skipped"
    assert "part-imag" in entry["reason"]
    assert not any(out.iterdir())


def test_combine_failure_fails_the_job(tmp_path, monkeypatch):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    write_series(in_dir / "dwi", "sub-01_ses-1_acq-a")

    def broken(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr("lib.rcvr_coil_combine.combine_coils", broken)
    with pytest.raises(RuntimeError, match="coil combination failed"):
        run_recon(in_dir, tmp_path / "out")
