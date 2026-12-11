"""Tests for the recon stage script (workflow/scripts/recon_combine.py)."""

import ast
import json
import runpy
import types
from pathlib import Path

import nibabel as nib
import numpy as np
import pytest

from lib import utils

SCRIPTS = Path(__file__).parent.parent.parent / "scripts"
SHAPE = (24, 24, 12)
# COIL outer, DIFFUSION inner (as written by the heudiconv hook)
LOOPS = (["COIL", "CYCLE", "DIFFUSION"], [2, 2, 3])
BIRDCAGE = "BIRDCAGE COIL"


class _NS(types.SimpleNamespace):
    def keys(self):
        return vars(self).keys()


def volume_scale(cyc, diff):
    """Signal scale identifying each (cycle, diffusion) volume."""
    return 1 + 2 * cyc + 0.5 * diff


def write_series(
    dwi_dir,
    name,
    coil=BIRDCAGE,
    n_coils=2,
    with_imag=True,
    seed=0,
    extra=None,
    ds_phase=0.0,
):
    """
    Write a part-real/part-imag DWI pair with n_coils coils, plus side files.
    extra: more sidecar fields; ds_phase: a phase ramp (along x) given to the
    whole series, as a double sample would have.
    """
    rng = np.random.default_rng(seed)
    order, sizes = LOOPS
    obj = np.zeros(SHAPE)
    obj[6:18, 6:18, 3:9] = 1.0
    obj = obj * np.exp(1j * ds_phase * np.linspace(-1, 1, SHAPE[0]))[:, None, None]
    phase = np.exp(1j * np.array([0.0, 1.2])[:n_coils])  # birdcage coil: constant phase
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
        **(extra or {}),
    }
    parts = [("real", data.real)] + ([("imag", data.imag)] if with_imag else [])
    for part, values in parts:
        base = dwi_dir / f"{name}_part-{part}_dwi"
        img = nib.Nifti1Image(np.round(values).astype(np.int16), np.eye(4))
        nib.save(img, f"{base}.nii.gz")
        Path(f"{base}.json").write_text(json.dumps(sidecar))
        Path(f"{base}.bval").write_text(" ".join(str(v) for v in range(n_vols)) + " \n")
        Path(f"{base}.shp0").write_text("1 2 3\n")


def run_recon(in_dir, out_root, birdcage_coils=(BIRDCAGE,), coil=True, dsamp=False):
    out = out_root / "bids-staging/sub-01/ses-1"
    qc = out_root / "qc/sub-01/ses-1"
    sm = types.SimpleNamespace(
        input=_NS(bids_subj_dir=str(in_dir)),
        output=_NS(
            bids_subj_dir=str(out),
            qc_figs=str(qc / "figs"),
            qc_summary=str(qc / "sub-01_ses-1_recon.json"),
        ),
        params=_NS(
            coil_combine=coil,
            dsamp_combine=dsamp,
            birdcage_coils=list(birdcage_coils),
            beta_val=30,
        ),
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
    assert "NumberOfCoils" not in sidecar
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
    _, summary = run_recon(session, tmp_path / "out", birdcage_coils=[])
    [entry] = summary["series"]
    assert entry["status"] == "combined"
    assert entry["combine_type"] == 2
    assert not entry["birdcage_coil_listed"]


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


def ds_extra(index, source=250002, time="10:00:00.000000"):
    """Sidecar fields of a double sample split by the prepdicom stage."""
    return {
        "SourceSeriesNumber": source,
        "DoubleSampleIndex": index,
        "SeriesNumber": source * 100 + index,
        "AcquisitionTime": time,
    }


def write_double_samples(dwi_dir, n_coils=2):
    for index, ds_phase in [(1, 0.0), (2, 0.8)]:
        write_series(
            dwi_dir,
            f"sub-01_ses-1_acq-dtiDS{index}",
            n_coils=n_coils,
            seed=index,
            extra=ds_extra(index),
            ds_phase=ds_phase,
        )


def load_functions():
    """
    The functions and constants of recon_combine.py, without running it
    (it runs main() when loaded).
    """
    tree = ast.parse((SCRIPTS / "recon_combine.py").read_text())
    body = [
        n
        for n in tree.body
        if isinstance(n, ast.FunctionDef)
        or (isinstance(n, ast.Import) and n.names[0].name in ("json", "re"))
        or (
            isinstance(n, ast.Assign)
            and all(isinstance(t, ast.Name) and t.id.isupper() for t in n.targets)
        )
    ]
    namespace = {
        "Path": Path,
        "build_stem": utils.build_stem,
        "parse_stem": utils.parse_stem,
        "set_entity": utils.set_entity,
    }
    exec(compile(ast.Module(body=body, type_ignores=[]), "recon", "exec"), namespace)
    return types.SimpleNamespace(**namespace)


def test_dsamp_base_stem():
    base = load_functions().dsamp_base_stem

    def name(*stems):
        return base(list(stems))

    # trailing DS<n> in acq
    assert name(
        "sub-01_acq-dtiDS1_dir-PA_part-real_dwi",
        "sub-01_acq-dtiDS2_dir-PA_part-real_dwi",
    ) == (
        "sub-01_acq-dti_dir-PA_part-real_dwi",
        None,
    )
    assert name("sub-01_acq-DS1_part-real_dwi", "sub-01_acq-DS2_part-real_dwi") == (
        "sub-01_part-real_dwi",
        None,
    )
    # run entity
    assert name(
        "sub-01_acq-dti_dir-PA_run-1_part-real_dwi",
        "sub-01_acq-dti_dir-PA_run-2_part-real_dwi",
    ) == (
        "sub-01_acq-dti_dir-PA_part-real_dwi",
        None,
    )
    # anything else: first name kept, with a warning
    stem, warning = name("sub-01_acq-a_part-real_dwi", "sub-01_acq-b_part-real_dwi")
    assert stem == "sub-01_acq-a_part-real_dwi" and "run-{item:01d}" in warning
    stem, warning = name("sub-01_echo-1_part-real_dwi", "sub-01_echo-2_part-real_dwi")
    assert stem == "sub-01_echo-1_part-real_dwi" and warning


def test_set_entity_keeps_bids_order():
    f = load_functions()
    entities, suffix = f.parse_stem("sub-01_ses-1_acq-dti_dir-PA_part-real_dwi")
    assert f.build_stem(f.set_entity(entities, "run", "2"), suffix) == (
        "sub-01_ses-1_acq-dti_dir-PA_run-2_part-real_dwi"
    )


def test_coil_then_dsamp_combine(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    write_double_samples(in_dir / "dwi")
    # Coil-combined only: kept as is
    write_series(in_dir / "dwi", "sub-01_ses-1_acq-b", seed=5)
    out, summary = run_recon(in_dir, tmp_path / "out", dsamp=True)

    names = sorted(p.name for p in (out / "dwi").glob("*.nii.gz"))
    assert names == [
        f"sub-01_ses-1_acq-{acq}_part-{part}_dwi.nii.gz"
        for acq in ["b", "dti"]
        for part in ["imag", "real"]
    ]

    base = out / "dwi/sub-01_ses-1_acq-dti_part-real_dwi"
    real = nib.load(f"{base}.nii.gz")
    imag = nib.load(str(base).replace("part-real", "part-imag") + ".nii.gz")
    assert real.shape == (*SHAPE, 6)
    combined = np.abs(real.get_fdata() + 1j * imag.get_fdata())
    signal = combined[6:18, 6:18, 3:9].mean(axis=(0, 1, 2))
    expected = [volume_scale(c, d) for c in range(2) for d in range(3)]
    np.testing.assert_allclose(
        signal / signal[0], np.array(expected) / expected[0], rtol=0.02
    )

    sidecar = json.loads(Path(f"{base}.json").read_text())
    assert "DoubleSampleIndex" not in sidecar
    assert sidecar["SourceSeriesNumber"] == 250002
    assert sidecar["DoubleSampleCombination"] == {
        "CombineType": 3,
        "NumberOfSamplesCombined": 2,
        "SeriesNumbers": [25000201, 25000202],
    }
    assert sidecar["CoilCombination"]["NumberOfCoilsCombined"] == 2
    assert sidecar["VolumeLoopSizes"] == [2, 3]
    assert Path(f"{base}.bval").read_text().split() == ["0", "1", "2", "3", "4", "5"]

    by_name = {e["series"]: e for e in summary["dsamp_series"]}
    assert by_name["dwi/sub-01_ses-1_acq-dti_dwi"]["status"] == "combined"
    assert by_name["dwi/sub-01_ses-1_acq-dti_dwi"]["double_sample_indices"] == [1, 2]
    fig = by_name["dwi/sub-01_ses-1_acq-dti_dwi"]["figure"]
    assert (tmp_path / "out/qc/sub-01/ses-1" / fig).is_file()


def test_single_double_sample_fails_the_job(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    write_series(in_dir / "dwi", "sub-01_ses-1_acq-cDS1", n_coils=1, extra=ds_extra(1))
    with pytest.raises(RuntimeError, match=r"only one double sample.*\{item\}"):
        run_recon(in_dir, tmp_path / "out", coil=False, dsamp=True)


def test_dsamp_only_needs_combined_coils(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    write_double_samples(in_dir / "dwi")
    out, summary = run_recon(in_dir, tmp_path / "out", coil=False, dsamp=True)
    [entry] = summary["dsamp_series"]
    assert entry["status"] == "skipped"
    assert "coils are not combined" in entry["reason"]
    assert not any(out.iterdir())


def test_dsamp_only_single_coil(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    write_double_samples(in_dir / "dwi", n_coils=1)
    out, summary = run_recon(in_dir, tmp_path / "out", coil=False, dsamp=True)
    [entry] = summary["dsamp_series"]
    assert entry["status"] == "combined"
    assert summary["series"] == []
    real = nib.load(out / "dwi/sub-01_ses-1_acq-dti_part-real_dwi.nii.gz")
    assert real.shape == (*SHAPE, 6)


def test_dsamp_failure_fails_the_job(tmp_path, monkeypatch):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    write_double_samples(in_dir / "dwi", n_coils=1)

    def broken(*args, **kwargs):
        raise ValueError("boom")

    monkeypatch.setattr("lib.rcvr_coil_combine.combine_coils", broken)
    with pytest.raises(RuntimeError, match="double-sample combination failed"):
        run_recon(in_dir, tmp_path / "out", coil=False, dsamp=True)


def test_true_runs_numbered_by_acquisition_time(tmp_path):
    """run-{item} over 2 true runs x 2 double samples: run-1..4 -> run-1, run-2."""
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    # Series 26 was acquired first, but series 25 comes first in the heuristic
    for item, (source, ds, time) in enumerate(
        [
            (25, 1, "11:00:00"),
            (25, 2, "11:00:00"),
            (26, 1, "09:00:00"),
            (26, 2, "09:00:00"),
        ],
        start=1,
    ):
        write_series(
            in_dir / "dwi",
            f"sub-01_ses-1_acq-dti_dir-PA_run-{item}",
            n_coils=1,
            seed=item,
            extra=ds_extra(ds, source=source, time=time),
        )
    out, summary = run_recon(in_dir, tmp_path / "out", coil=False, dsamp=True)
    names = sorted(p.name for p in (out / "dwi").glob("*.nii.gz"))
    assert names == [
        f"sub-01_ses-1_acq-dti_dir-PA_run-{run}_part-{part}_dwi.nii.gz"
        for run in (1, 2)
        for part in ("imag", "real")
    ]
    for run, source in [(1, 26), (2, 25)]:
        for part in ("real", "imag"):
            sidecar = json.loads(
                (
                    out
                    / f"dwi/sub-01_ses-1_acq-dti_dir-PA_run-{run}_part-{part}_dwi.json"
                ).read_text()
            )
            assert sidecar["SourceSeriesNumber"] == source
            assert sidecar["DoubleSampleCombination"]["SeriesNumbers"] == [
                source * 100 + 1,
                source * 100 + 2,
            ]
    assert all(
        e["status"] == "combined" and not e["warnings"] for e in summary["dsamp_series"]
    )


def test_single_true_run_drops_run(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    for item in (1, 2):
        write_series(
            in_dir / "dwi",
            f"sub-01_ses-1_acq-dti_dir-PA_run-{item}",
            n_coils=1,
            seed=item,
            extra=ds_extra(item),
        )
    out, _ = run_recon(in_dir, tmp_path / "out", coil=False, dsamp=True)
    assert sorted(p.name for p in (out / "dwi").glob("*_part-real_dwi.*")) == [
        "sub-01_ses-1_acq-dti_dir-PA_part-real_dwi.bval",
        "sub-01_ses-1_acq-dti_dir-PA_part-real_dwi.json",
        "sub-01_ses-1_acq-dti_dir-PA_part-real_dwi.nii.gz",
        "sub-01_ses-1_acq-dti_dir-PA_part-real_dwi.shp0",
    ]


def test_different_acquisition_times_warn(tmp_path):
    in_dir = tmp_path / "in"
    (in_dir / "dwi").mkdir(parents=True)
    for item, time in [(1, "10:00:00"), (2, "10:30:00")]:
        write_series(
            in_dir / "dwi",
            f"sub-01_ses-1_acq-dtiDS{item}",
            n_coils=1,
            seed=item,
            extra=ds_extra(item, time=time),
        )
    _, summary = run_recon(in_dir, tmp_path / "out", coil=False, dsamp=True)
    [entry] = summary["dsamp_series"]
    assert entry["status"] == "combined"
    assert any("AcquisitionTime" in w for w in entry["warnings"])
