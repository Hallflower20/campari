"""fit_batch end to end on synthetic bundles."""

import json
import os
import signal

import numpy as np
import pandas as pd
import pytest

from campari.decam import fit_batch as fb
from campari.decam.bundle import StampSet, write_stampset
from campari.decam.runner import load_covariance
from campari.decam.simulate import simulate_stampset, triangle_lightcurve

CAMPARI = "photometry.campari."
SMALL = {CAMPARI + "cutout_size": 17, CAMPARI + "grid_options.subsize": 17, CAMPARI + "grid_options.cutoff": 7,
         CAMPARI + "grid_options.spacing": 4}
MJDS = np.concatenate([np.linspace(0, 90, 8), np.linspace(101, 199, 6)])


def write_target(folder, name, light=None, bands="gr", mjds=MJDS, seed=0, **attrs):
    sets = [simulate_stampset(name=name, band=band, mjds=mjds, lightcurve=light, seed=seed + k)[0]
            for k, band in enumerate(bands)]
    for k, s in enumerate(sets):
        s.epochs["expnum"] += 1000 * k
    write_stampset(folder / f"{name}.h5", StampSet.concatenate(sets, attrs=sets[0].attrs | attrs), "bundle")


@pytest.fixture
def setup(tmp_path):
    folder = tmp_path / "bundles"
    write_target(folder, "sn1", triangle_lightcurve(150, 100, 130, 200), seed=10)
    write_target(folder, "sn2", triangle_lightcurve(80, 100, 130, 200), bands="gri", seed=20)
    write_target(folder, "blank1", seed=30)
    write_target(folder, "star1", lambda mjd: 5000.0, seed=40)
    write_target(folder, "short", mjds=MJDS[6:10], seed=50)
    write_target(folder, "nowindow", seed=60)
    (folder / "broken.h5").write_bytes(b"this is not an HDF5 file")
    kinds = {"sn1": "sn", "sn2": "sn", "blank1": "blank", "star1": "star", "short": "sn", "broken": "sn"}
    table = pd.DataFrame([{"name": n, "kind": k, "mjd_start": 0.0 if k == "star" else 100.0,
                           "mjd_end": 1e5 if k == "star" else 200.0, "source": k} for n, k in kinds.items()])
    return {"bundles": folder, "windows": table, "out_dir": tmp_path / "fits", "overrides": SMALL}


def actions(results):
    return {(r["name"], r["band"]): r["action"] for r in results.to_dict("records")}


EXPECTED = ({(n, b): "done" for n in ("sn1", "blank1", "star1") for b in "gr"}
            | {("sn2", b): "done" for b in "gri"}
            | {(n, "i"): "skipped" for n in ("sn1", "blank1", "star1")}
            | {("short", b): "skipped" for b in "gri"}
            | {(n, b): "failed" for n in ("broken", "nowindow") for b in "gri"})


@pytest.mark.parametrize("workers", [1, 2])
def test_outcomes_and_files(setup, workers):
    results = fb.fit_batch(**setup, bands="gri", workers=workers)
    assert actions(results) == EXPECTED
    out = setup["out_dir"]

    table, cov = pd.read_parquet(out / "sn1_r.parquet"), load_covariance(out / "sn1_r_cov.npz")
    assert table["IN_WINDOW"].sum() == 6 and len(table) == 14 and set(table["band"]) == {"r"}
    truth = triangle_lightcurve(150, 100, 130, 200)(table["MJD"].to_numpy())
    used = table["IN_WINDOW"].to_numpy()
    assert np.all(np.abs(table["FLUXCAL"] - truth)[used] < 5 * table["FLUXCALERR"][used])
    assert cov["flux_cov"].shape == (6, 6)
    # The star has a flux at every epoch and no grid.
    star = pd.read_parquet(out / "star1_g.parquet")
    assert star["IN_WINDOW"].all() and abs(star["FLUXCAL"].mean() / 5000 - 1) < 0.01

    marker = json.loads((out / "sn1_r.json").read_text())
    assert marker["status"] == "done" and marker["recipe"] == "SIMULATED" and marker["seconds"] > 0
    assert (marker["n_epochs"], marker["n_window"], marker["n_anchor"]) == (14, 6, 8)
    assert 0.8 < marker["chi2_dof"] < 1.2
    assert marker["config_digest"] == json.loads((out / fb.CONFIG_FILE).read_text())["config_digest"]
    broken = json.loads((out / "broken_g.json").read_text())
    assert "OSError" in broken["message"] and "Traceback" in broken["traceback"]
    assert "windows table" in json.loads((out / "nowindow_g.json").read_text())["message"]

    summary = pd.read_csv(out / fb.SUMMARY_FILE)
    assert summary["status"].value_counts().to_dict() == {"done": 9, "skipped": 6, "failed": 6}
    assert not [p.name for p in out.iterdir() if p.name.startswith(".")]  # no temporary files left
    text = fb.describe(results)
    assert "9 succeeded, 6 failed, 6 skipped" in text and "FAILED broken g" in text


def test_rerun_keeps_finished_fits(setup):
    fb.fit_batch(**setup, names=["sn1", "broken"], bands="g")
    out = setup["out_dir"]
    before = (out / "sn1_g.parquet").stat().st_mtime_ns
    write_target(setup["bundles"], "broken", seed=70)  # repaired
    again = fb.fit_batch(**setup, names=["sn1", "broken"], bands="gr")
    assert actions(again) == {("sn1", "g"): "kept", ("sn1", "r"): "done", ("broken", "g"): "done",
                              ("broken", "r"): "done"}
    assert (out / "sn1_g.parquet").stat().st_mtime_ns == before
    assert actions(fb.fit_batch(**setup, names=["sn1"], bands="g", overwrite=True)) == {("sn1", "g"): "done"}


def test_changed_window_or_recipe_is_refitted(setup):
    run = {**setup, "names": ["sn1", "sn2"], "bands": "g"}
    fb.fit_batch(**run)
    moved = setup["windows"].copy()
    moved.loc[moved["name"] == "sn1", "mjd_end"] = 180.0
    assert actions(fb.fit_batch(**run | {"windows": moved})) == {("sn1", "g"): "done", ("sn2", "g"): "kept"}
    write_target(setup["bundles"], "sn2", seed=20, recipe="OTHER")
    assert actions(fb.fit_batch(**run | {"windows": moved})) == {("sn1", "g"): "kept", ("sn2", "g"): "done"}


def test_refuses_to_mix_configs(setup):
    fb.fit_batch(**setup, names=["sn1"], bands="g")
    other = SMALL | {CAMPARI + "solver_options.smoothness": 1e-4}
    for overwrite in (False, True):
        with pytest.raises(ValueError, match="another output directory|Use another"):
            fb.fit_batch(**setup | {"overrides": other}, names=["sn1"], bands="r", overwrite=overwrite)
    assert not (setup["out_dir"] / "sn1_r.json").exists()


def test_a_failed_refit_leaves_no_stale_output(setup):
    run = {**setup, "names": ["sn1"], "bands": "g"}
    fb.fit_batch(**run)
    (setup["bundles"] / "sn1.h5").write_bytes(b"damaged")
    assert actions(fb.fit_batch(**run, overwrite=True)) == {("sn1", "g"): "failed"}
    assert not (setup["out_dir"] / "sn1_g.parquet").exists()
    assert not (setup["out_dir"] / "sn1_g_cov.npz").exists()


def test_a_killed_worker_only_loses_its_target(setup, monkeypatch):
    real = fb._fit_one

    def deadly(stampset, name, *args):
        if name == "sn2":
            os.kill(os.getpid(), signal.SIGKILL)
        return real(stampset, name, *args)

    monkeypatch.setattr(fb, "_fit_one", deadly)  # inherited by the forked workers
    results = fb.fit_batch(**setup, names=["sn1", "sn2", "blank1", "star1"], bands="g", workers=2)
    assert actions(results) == {("sn1", "g"): "done", ("sn2", "g"): "failed", ("blank1", "g"): "done",
                                ("star1", "g"): "done"}
    assert "died" in json.loads((setup["out_dir"] / "sn2_g.json").read_text())["message"]


def test_command_line(setup, tmp_path, capsys):
    import yaml
    from campari.decam.runner import DEFAULT_CONFIG
    config = yaml.safe_load(DEFAULT_CONFIG.read_text())
    config["photometry"]["campari"]["cutout_size"] = 17
    config["photometry"]["campari"]["grid_options"] |= {"subsize": 17, "cutoff": 7, "spacing": 4}
    (tmp_path / "small.yaml").write_text(yaml.safe_dump(config))
    setup["windows"].to_csv(tmp_path / "windows.csv", index=False)
    (tmp_path / "names.txt").write_text("sn1\nstar1\n")
    args = ["--bundles", str(setup["bundles"]), "--windows", str(tmp_path / "windows.csv"), "--out-dir",
            str(setup["out_dir"]), "--names-file", str(tmp_path / "names.txt"), "--bands", "gr", "--config",
            str(tmp_path / "small.yaml")]
    assert fb.main(args) == 0
    assert "4 fits: 4 succeeded" in capsys.readouterr().out
    assert fb.main(args) == 0
    assert "4 already finished" in capsys.readouterr().out
    (tmp_path / "names.txt").write_text("broken\n")
    assert fb.main(args) == 1
