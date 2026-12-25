# Standard Library
import json

# Common Library
import numpy as np
import pandas as pd
import pytest

# SN Photometry Pipeline
from campari.decam import scoring


def make_bench():
    """Six supernovae, g and r, one single-exposure night and one nightly (two-exposure) night each."""
    rows = []
    for k in range(6):
        for b, band in enumerate("gr"):
            for night, match in enumerate(("same_exposure", "same_night")):
                mjd = 56538.2 + 5 * night + 0.01 * b
                flux = 1000.0 * (1 + 0.2 * k + 0.1 * night)
                rows.append(
                    {
                        "SNID": str(100 + k),
                        "band": band,
                        "FIELD": "S1" if k < 3 else "C3",
                        "NIGHT": scoring.night_of([mjd])[0],
                        "EXPNUM": 1000 + 100 * k + 10 * night + 2 * b,
                        "CCDNUM": 5,
                        "MJD": mjd,
                        "match": match,
                        "F_REF": flux,
                        "E_REF": 10.0,
                        "F_LOO": flux,
                        "E_REF_PRED": 10.0,
                        "PRED_SNR": flux / 100.0 if night == 0 else 7.0,
                        "F_SFFT": flux * 0.99,
                        "E_SFFT": 20.0,
                    }
                )
    return pd.DataFrame(rows)


def make_exposures(bench, scale):
    """Per-exposure table: nightly rows are split into two exposures bracketing the nightly flux."""
    rows = []
    for r in bench.itertuples():
        parts = [(0, 0.0)] if r.match == "same_exposure" else [(0, -5.0), (1, 5.0)]
        for i, step in parts:
            rows.append(
                {
                    "SNID": r.SNID,
                    "band": r.band,
                    "EXPNUM": r.EXPNUM + i,
                    "CCDNUM": r.CCDNUM,
                    "MJD": r.MJD + 0.002 * i,
                    "FLUXCAL": r.F_REF * scale[r.band] + step,
                    "FLUXCALERR": 14.0,
                }
            )
    return pd.DataFrame(rows)


def test_night_of():
    assert scoring.night_of([56538.385, 56537.99, 56538.999]).tolist() == ["2013-09-02", "2013-09-02", "2013-09-03"]


def test_estimators():
    assert scoring.lower_median(np.array([4.0, 1.0, 3.0, 2.0])) == 2.0
    mag = np.linspace(20, 24, 200)
    dm = 3.0 * mag + np.tile([-1.0, 1.0], 100)
    dm[7] = 1e5
    assert scoring.magnitude_slope(mag, dm) == pytest.approx(3.0, abs=0.05)


def test_align_single_and_nightly():
    bench = make_bench()
    flux, err, n_used = scoring.align_method(bench, make_exposures(bench, {"g": 1.0, "r": 1.0}))
    nightly = (bench["match"] == "same_night").to_numpy()
    np.testing.assert_allclose(flux, bench["F_REF"])
    np.testing.assert_allclose(err[~nightly], 14.0)
    np.testing.assert_allclose(err[nightly], 14.0 / np.sqrt(2))
    assert n_used[nightly].tolist() == [2] * nightly.sum()


def test_align_refuses_repeated_exposures():
    bench = make_bench()
    table = make_exposures(bench, {"g": 1.0, "r": 1.0})
    with pytest.raises(ValueError):
        scoring.align_method(bench, pd.concat([table, table.iloc[:1]]))


def test_methods_share_epochs_and_offsets():
    bench = make_bench()
    new = make_exposures(bench, {"g": 1.0, "r": 0.98}).iloc[1:]  # drop one benchmark epoch
    scores, diffs = scoring.score_methods(bench, {"sfft": scoring.SFFT, "new": new}, thresholds=(5,), n_boot=50)
    both = scores.set_index(["method", "band"])
    assert both.loc[("sfft", "griz"), "n_epochs"] == both.loc[("new", "griz"), "n_epochs"] == len(bench) - 1
    assert both.loc[("sfft", "g"), "median_mmag"] == pytest.approx(0.01 * scoring.MMAG)
    assert both.loc[("new", "r"), "median_mmag"] == pytest.approx(0.02 * scoring.MMAG)
    assert both.loc[("new", "g"), "median_mmag"] == pytest.approx(0.0, abs=1e-9)
    r_pair = diffs.set_index("band").loc["r"]
    assert r_pair["median_delta_mmag"] == pytest.approx(-0.01 * scoring.MMAG)


def test_selection_ignores_method_flux():
    bench = make_bench()
    bench["F_SFFT"] = -bench["F_SFFT"]
    scores, _ = scoring.score_methods(bench, {"sfft": scoring.SFFT}, thresholds=(5,), bands=("griz",), n_boot=10)
    assert scores["n_epochs"].iloc[0] == (bench["PRED_SNR"] > 5).sum()


def test_colours_and_fields():
    bench = make_bench()
    new = make_exposures(bench, {"g": 1.0, "r": 0.98})
    colours = scoring.score_colours(bench, {"new": new}, thresholds=(5,), fields=["S1"], n_boot=50)
    assert colours["colour"].tolist() == ["g-r"]
    assert colours["n_pairs"].iloc[0] == 6
    assert colours["median_mmag"].iloc[0] == pytest.approx(-0.02 * scoring.MMAG)


def test_load_benchmark_cosmology_list_and_sfft_source(tmp_path):
    frame = pd.DataFrame({column: [1.0] * 3 for column in scoring.BENCHMARK_COLUMNS})
    frame["DES_SNID"] = ["11", "11", "12"]
    frame["REQ"] = ["BOX1", "BOX1", "BOX2"]
    for column in ("BATCH", "band", "det"):
        frame[column] = "x"
    frame["dir"] = ["d0", "d1", "d0"]
    frame.to_parquet(tmp_path / "rows.parquet")
    (tmp_path / "cids.csv").write_text("CID,IDSURVEY\n11,10\n12,5\n")
    (tmp_path / "export_zp27.5").mkdir()
    export = frame.loc[:1, ["REQ", "BATCH", "band", "dir", "det"]].rename(columns={"REQ": "SNID"})
    export["FLUX_OURS_BASESUB"], export["FLUXERR_OURS_BASESUB"] = [2.0, 3.0], 1.0
    export["HAS_BASELINE"] = [True, False]
    export.to_parquet(tmp_path / "export_zp27.5" / "points.parquet")
    bench = scoring.load_benchmark(tmp_path / "rows.parquet", tmp_path / "cids.csv")
    assert bench["SNID"].tolist() == ["11", "11"]
    assert bench["F_SFFT"].iloc[0] == 2.0 and np.isnan(bench["F_SFFT"].iloc[1])
    matched = scoring.load_benchmark(tmp_path / "rows.parquet", tmp_path / "cids.csv", sfft="matched")
    assert matched["F_SFFT"].tolist() == [1.0, 1.0]


def make_curves(n_sn=40, n_night=12, err_a=10.0, err_b=10.0, offset=0.0, seed=3, level_step=10.0, level0=40.0):
    """Flat-topped light curves seen by two methods; ``a`` is fainter than ``b`` by the fraction ``offset``."""
    rng = np.random.default_rng(seed)
    a, b = [], []
    for k in range(n_sn):
        for band in "gr":
            level = level0 + level_step * k
            for n in range(n_night):
                common = {"SNID": f"sn{k}", "band": band, "MJD": 59000.2 + 4 * n + (0.01 if band == "r" else 0.0)}
                a.append({**common, "FLUXCAL": level * (1 - offset) + rng.normal(0, err_a), "FLUXCALERR": err_a})
                b.append({**common, "FLUXCAL": level + rng.normal(0, err_b), "FLUXCALERR": err_b})
    return pd.DataFrame(a), pd.DataFrame(b)


def test_field_is_the_des_field_in_every_season(tmp_path):
    """A matched-epoch table may name the pointing in FIELD for some seasons; the DES field then comes from FIELD_des,
    in the full table and in the keys-only one, so that a cut on fields keeps every season."""
    inverse = {v: k for k, v in scoring.BENCHMARK_COLUMNS.items()}
    rows = make_bench().assign(REQ="r", BATCH="b", dir="d", det=1, kind="k", n_exp=1).rename(columns=inverse)
    rows["FIELD_des"] = rows["FIELD"]
    early = rows["DES_SNID"].isin(["100", "103"])  # one supernova of each field, as if from an early season
    rows.loc[early, "FIELD"] = "P042821p00001-x2013-2014"
    rows.to_parquet(tmp_path / "rows.parquet")
    pd.DataFrame({"CID": [str(100 + k) for k in range(6)], "IDSURVEY": "10"}).to_csv(tmp_path / "cids.csv", index=False)

    bench = scoring.load_benchmark(tmp_path / "rows.parquet", tmp_path / "cids.csv", sfft="matched")
    assert sorted(bench["FIELD"].unique()) == ["C3", "S1"]
    assert set(bench.loc[bench["SNID"].isin(["100", "103"]), "POINTING"]) == {"P042821p00001-x2013-2014"}
    keys = scoring.load_benchmark_keys(tmp_path / "rows.parquet", tmp_path / "cids.csv")
    assert sorted(keys["FIELD"].unique()) == ["C3", "S1"] and len(keys) == len(bench)
    scores, _ = scoring.score_methods(bench, {"sfft": scoring.SFFT}, fields=["S1"], thresholds=(5,), bands=("gr",),
                                      n_boot=20)
    assert scores["n_sne"].iloc[0] == 3  # all three S1 supernovae, the early-season one included


def test_join_pair_nightly_single_and_unmatched():
    base = {"SNID": "s", "band": "g", "FLUXCALERR": 2.0}
    a = pd.DataFrame(
        [{**base, "MJD": 59000.20, "FLUXCAL": 9.0}, {**base, "MJD": 59000.21, "FLUXCAL": 11.0},
         {**base, "MJD": 59004.20, "FLUXCAL": 5.0}, {**base, "MJD": 59008.20, "FLUXCAL": 7.0}]
    )
    b = pd.DataFrame(
        [{**base, "MJD": 59000.205, "FLUXCAL": 10.5, "kind": "nightly"},
         {**base, "MJD": 59004.2001, "FLUXCAL": 5.5, "kind": "single"},
         {**base, "MJD": 59012.20, "FLUXCAL": 1.0, "kind": "nightly"}]
    )
    joined, a_only, b_only = scoring.join_pair(a, b)
    assert joined["F_a"].tolist() == [10.0, 5.0]
    assert joined["F_b"].tolist() == [10.5, 5.5]
    assert joined["E_a"].iloc[0] == pytest.approx(np.sqrt(2.0))
    assert a_only["FLUXCAL"].tolist() == [7.0] and b_only["FLUXCAL"].tolist() == [1.0]
    swapped, _, _ = scoring.join_pair(b, a)
    assert swapped["F_b"].tolist() == [10.0, 5.0] and swapped["F_a"].tolist() == [10.5, 5.5]


def test_score_pair_offset_and_completeness():
    a, b = make_curves(err_a=1.0, err_b=1.0, offset=0.02)
    a = a.iloc[2:]
    for selection in ("loo", "mean"):
        scores, complete = scoring.score_pair(a, b, selection=selection, n_boot=50)
        row = scores.set_index(["snr_min", "band"]).loc[(10, "griz")]
        assert row["median_mmag"] == pytest.approx(0.02 * scoring.MMAG, abs=0.5)
        assert row["err_ratio"] == 1.0
        griz = complete.set_index("band").loc["griz"]
        assert (griz["both"], griz["a_only"], griz["b_only"]) == (len(b) - 2, 0, 2)


def test_mean_cut_biases_unequal_errors_but_loo_does_not():
    # every epoch sits at the mean cut's threshold, where the selection acts
    a, b = make_curves(n_sn=200, err_a=30.0, err_b=8.0, level0=110.0, level_step=0.0)
    keywords = {"thresholds": (5,), "bands": ("griz",), "n_boot": 2}
    loo = scoring.score_pair(a, b, selection="loo", **keywords)[0].iloc[0]
    mean = scoring.score_pair(a, b, selection="mean", **keywords)[0].iloc[0]
    assert abs(loo["median_mmag"]) < 10
    assert mean["median_mmag"] < -20  # the noisier method reads brighter among epochs that pass


def test_load_debass_sfft_filters_and_deduplicates(tmp_path):
    row = {
        "TARGET_SNID": "2021a", "REQ": "BOX1", "band": "g", "kind": "nightly", "MJD": 59000.2, "dir": "d0",
        "det": "N1", "E_OURS": 1.0, "X_DIFF": 100.0, "Y_DIFF": 100.0, "FLUX_OURS_BASESUB": 5.0,
        "FLUXERR_OURS_BASESUB": 1.0, "HAS_BASELINE": True,
    }  # fmt: skip
    rows = [row, {**row, "det": "N2", "FLUXERR_OURS_BASESUB": 2.0}, {**row, "MJD": 59004.2, "dir": "d1"},
            {**row, "MJD": 59008.2, "dir": "d2", "HAS_BASELINE": False}]
    pd.DataFrame(rows).to_parquet(tmp_path / "points.parquet")
    out = scoring.load_debass_sfft(points=tmp_path / "points.parquet")
    assert out.attrs["counts"] == {"export": (4, 1), "has_baseline": (3, 1), "deduplicated": (2, 1)}
    assert out["SNID"].tolist() == ["2021a", "2021a"] and out["FLUXCALERR"].tolist() == [1.0, 1.0]


# Fit directories ----------------------------------------------------------------------------------------------


def write_fit(directory, name, band, epochs, correlation=0.0, digest="abc", cov=True, status="done"):
    """A fit_batch-like fit. ``epochs``: dicts with mjd, flux, err and optionally in_window, used, flag."""
    directory.mkdir(exist_ok=True)
    marker = {"name": name, "band": band, "status": status, "kind": "sn", "config_digest": digest}
    (directory / f"{name}_{band}.json").write_text(json.dumps(marker))
    if status != "done":
        return
    table = pd.DataFrame(
        [{"MJD": e["mjd"], "EXPNUM": e["expnum"], "CCDNUM": 5, "DETPOS": "N4", "IN_WINDOW": e.get("in_window", True),
          "FLUX_FLAG": e.get("flag", 0), "USED": e.get("used", True), "FLUXCAL": e["flux"],
          "FLUXCALERR": e["err"]} for e in epochs]
    )  # fmt: skip
    table.to_parquet(directory / f"{name}_{band}.parquet", index=False)
    window = table[table["IN_WINDOW"]]
    error = window["FLUXCALERR"].to_numpy(float)
    matrix = correlation * np.outer(error, error) if cov else np.zeros((len(error),) * 2)
    np.fill_diagonal(matrix, (0.8 * error) ** 2)  # the saved diagonal lacks the photon terms
    if cov:
        np.savez(directory / f"{name}_{band}_cov.npz", flux_cov=matrix, expnum=window["EXPNUM"],
                 ccdnum=window["CCDNUM"], mjd=window["MJD"])  # fmt: skip


def write_windows(path, targets):
    """A window table; ``targets``: name -> columns that differ from an unflagged pipeline window."""
    rows = [{"name": name, "kind": "sn", "mjd_start": 58000.0, "mjd_end": 60000.0, "source": "pipeline",
             "intervals": "58000.0:60000.0", "has_pipeline_window": True, "coherent_dark_light": False,
             "dark_light_flag": False, **extra} for name, extra in targets.items()]  # fmt: skip
    pd.DataFrame(rows).to_csv(path, index=False)
    return path


def night_of_epochs():
    return [{"mjd": 59000.20, "expnum": 1, "flux": 10.0, "err": 1.0},
            {"mjd": 59000.21, "expnum": 2, "flux": 20.0, "err": 2.0}]  # fmt: skip


def test_combine_epochs_uses_covariance(tmp_path):
    write_fit(tmp_path / "f", "11", "g", night_of_epochs(), correlation=0.4)
    fits = scoring.collect_fits(tmp_path / "f", include_flagged=True)
    flux, err, weighting = scoring.combine_epochs(fits.table, fits.covariances)
    inverse = np.linalg.inv(np.array([[1.0, 0.8], [0.8, 4.0]]))  # diagonal is FLUXCALERR**2
    one = np.ones(2)
    assert weighting == "covariance"
    assert flux == pytest.approx(one @ inverse @ [10.0, 20.0] / (one @ inverse @ one))
    assert err == pytest.approx(np.sqrt(1 / (one @ inverse @ one)))
    flux, err, weighting = scoring.combine_epochs(fits.table)
    assert (flux, weighting) == (pytest.approx(12.0), "diagonal")
    assert err == pytest.approx(np.sqrt(0.8))


def test_missing_covariance_falls_back(tmp_path):
    write_fit(tmp_path / "f", "11", "g", night_of_epochs(), cov=False)
    fits = scoring.collect_fits(tmp_path / "f", include_flagged=True)
    nightly = scoring.combine_nightly(fits.table, fits.covariances)
    assert nightly["weighting"].tolist() == ["diagonal_fallback"]
    assert nightly["FLUXCAL"].iloc[0] == pytest.approx(12.0)


def test_collect_fits_drops_and_counts(tmp_path):
    epochs = [{"mjd": 59000.2 + i, "expnum": i, "flux": 1.0, "err": 1.0} for i in range(6)]
    epochs[0]["in_window"], epochs[1]["used"], epochs[2]["flag"] = False, False, 2
    epochs[3]["flux"], epochs[4]["err"] = np.nan, np.inf
    write_fit(tmp_path / "f", "11", "g", epochs, cov=False)
    write_fit(tmp_path / "f", "11", "r", epochs, status="failed")
    fits = scoring.collect_fits(tmp_path / "f", names=["11", "99"], bands="gr", include_flagged=True)
    assert fits.table["EXPNUM"].tolist() == [5]
    summary = fits.summary.set_index(["SNID", "band"])
    assert summary.loc[("11", "g"), list(scoring.DROP_REASONS)].tolist() == [1, 1, 1, 1, 1]
    assert summary.loc[("11", "r"), "status"] == "failed"
    assert summary.loc[("99", "g"), "status"] == "missing"
    keys = scoring.collect_fits(tmp_path / "f", keys_only=True, include_flagged=True)
    assert "FLUXCAL" not in keys.table and "FLUXCAL" not in keys.epochs and keys.covariances == {}


def test_mixed_config_refused(tmp_path):
    write_fit(tmp_path / "a", "11", "g", night_of_epochs(), digest="x")
    write_fit(tmp_path / "b", "12", "g", night_of_epochs(), digest="y")
    with pytest.raises(ValueError, match="config digests"):
        scoring.collect_fits([tmp_path / "a", tmp_path / "b"], include_flagged=True)
    mixed = scoring.collect_fits([tmp_path / "a", tmp_path / "b"], allow_mixed_config=True, include_flagged=True)
    assert mixed.digests == ("x", "y")
    with pytest.raises(ValueError, match="is fitted in"):
        scoring.collect_fits([tmp_path / "a", tmp_path / "a"], include_flagged=True)


def write_des(tmp_path):
    """Benchmark, export, identifier list and fit directory for one supernova: two g and two r nights."""
    rows = []
    for band, expnum, mjd, match in (("g", 1, 59000.20, "same_night"), ("g", 3, 59004.20, "same_exposure"),
                                     ("r", 5, 59000.22, "same_exposure"), ("r", 7, 59004.22, "same_exposure")):
        rows.append({
            "DES_SNID": "11", "band": band, "FIELD": "S1", "night": scoring.night_of([mjd])[0], "EXPNUM": expnum,
            "CCDNUM": 5, "MJD_des": mjd, "kind": "single", "match": match, "n_exp": 1, "FLUXCAL": 100.0,
            "FLUXCALERR": 1.0, "F_LOO": 100.0, "E_DES_P": 1.0, "PRED_SNR": 100.0, "FLUX_OURS_BASESUB": 99.0,
            "FLUXERR_OURS_BASESUB": 1.0, "REQ": "BOX1", "BATCH": "b", "dir": f"d{expnum}", "det": "N4",
        })  # fmt: skip
    frame = pd.DataFrame(rows)
    frame.to_parquet(tmp_path / "rows.parquet")
    (tmp_path / "cids.csv").write_text("CID,IDSURVEY\n11,10\n")
    (tmp_path / "export_zp27.5").mkdir()
    export = frame[["REQ", "BATCH", "band", "dir", "det", "FLUX_OURS_BASESUB", "FLUXERR_OURS_BASESUB"]]
    export.rename(columns={"REQ": "SNID"}).assign(HAS_BASELINE=True).to_parquet(
        tmp_path / "export_zp27.5" / "points.parquet")  # fmt: skip
    fits = tmp_path / "fits"
    write_fit(fits, "11", "g", [{"mjd": 59000.20, "expnum": 1, "flux": 98.0, "err": 1.0},
                                {"mjd": 59000.21, "expnum": 2, "flux": 98.0, "err": 1.0},
                                {"mjd": 59004.20, "expnum": 3, "flux": 98.0, "err": 1.0, "used": False}],
              correlation=0.3)  # fmt: skip
    write_fit(fits, "11", "r", [{"mjd": 59000.22, "expnum": 5, "flux": 98.0, "err": 1.0}])
    write_windows(tmp_path / "windows.csv", {"11": {}})
    return ["des", "--fits", str(fits), "--benchmark", str(tmp_path / "rows.parquet"), "--cids",
            str(tmp_path / "cids.csv"), "--windows", str(tmp_path / "windows.csv")]  # fmt: skip


def test_cli_refuses_without_confirmation(tmp_path, capsys, monkeypatch):
    arguments = write_des(tmp_path)

    def forbidden(*args, **kwargs):
        raise AssertionError("data read before the refusal")

    monkeypatch.setattr(scoring.pq, "read_table", forbidden)
    for extra in ([], ["--i-confirm-settings-are-frozen", " "]):
        with pytest.raises(SystemExit) as error:
            scoring.main(arguments + extra)
        assert error.value.code != 0
        assert "refusing" in capsys.readouterr().err


def test_cli_dry_run_reads_no_fluxes(tmp_path, monkeypatch):
    arguments = write_des(tmp_path)
    read = scoring.pq.read_table
    seen = []

    def spy(path, columns=None, **kwargs):
        seen.extend(columns)
        return read(path, columns=columns, **kwargs)

    monkeypatch.setattr(scoring.pq, "read_table", spy)
    monkeypatch.setattr(scoring.np, "load", lambda *a, **k: pytest.fail("covariance read in a dry run"))
    assert scoring.main(arguments + ["--dry-run", "--out", str(tmp_path / "dry")]) == 0
    assert not [c for c in seen if "FLUX" in c.upper() and c != "FLUX_FLAG" or c in ("F_LOO", "PRED_SNR")]
    coverage = pd.read_csv(tmp_path / "dry" / "coverage_all_band.csv").set_index("band")
    assert coverage.loc["g", "matched"] == 1 and coverage.loc["g", "rejected"] == 1
    assert coverage.loc["r", "matched"] == 1 and coverage.loc["r", "epoch_not_in_fit"] == 1


def test_cli_des_end_to_end(tmp_path):
    arguments = write_des(tmp_path)
    out = tmp_path / "out"
    assert scoring.main(arguments + ["--i-confirm-settings-are-frozen", "v1", "--out", str(out), "--n-boot", "5"]) == 0
    record = json.loads((out / "run.json").read_text())
    assert record["frozen_tag"] == "v1" and record["weighting"] == {"covariance": 1, "single": 1}
    scores = pd.read_csv(out / "scores.csv").set_index(["method", "snr_min", "band"])
    assert scores.loc[("smp", 5, "griz"), "n_epochs"] == scores.loc[("sfft", 5, "griz"), "n_epochs"] == 2
    assert scores.loc[("smp", 5, "griz"), "median_mmag"] == pytest.approx(0.02 * scoring.MMAG)
    assert "v1" in (out / "summary.txt").read_text()


def test_cli_debass_end_to_end(tmp_path):
    points, fits = tmp_path / "points.parquet", tmp_path / "fits"
    rows = [{"TARGET_SNID": "2021a", "REQ": "BOX1", "band": "g", "kind": "nightly", "MJD": 59000.205 + 4 * n,
             "dir": f"d{n}", "det": "N4", "E_OURS": 1.0, "X_DIFF": 100.0, "Y_DIFF": 100.0,
             "FLUX_OURS_BASESUB": 100.0, "FLUXERR_OURS_BASESUB": 1.0, "HAS_BASELINE": True}
            for n in range(5)]  # fmt: skip
    pd.DataFrame(rows).to_parquet(points)
    epochs = [{"mjd": 59000.2 + 4 * n + 0.01 * k, "expnum": 10 * n + k, "flux": 98.0, "err": 1.0}
              for n in range(5) for k in range(2)]  # fmt: skip
    write_fit(fits, "2021a", "g", epochs)
    table = write_windows(tmp_path / "windows.csv", {"2021a": {}})
    arguments = ["debass", "--fits", str(fits), "--points", str(points), "--windows", str(table), "--n-boot", "5"]
    assert scoring.main(arguments + ["--dry-run", "--out", str(tmp_path / "dry")]) == 0
    assert pd.read_csv(tmp_path / "dry" / "coverage_band.csv")["both"].tolist() == [5]
    out = tmp_path / "out"
    assert scoring.main(arguments + ["--i-confirm-settings-are-frozen", "v1", "--out", str(out)]) == 0
    assert json.loads((out / "run.json").read_text())["weighting"] == {"covariance": 5}
    scores = pd.read_csv(out / "scores_loo.csv").set_index(["snr_min", "band"])
    assert scores.loc[(10, "g"), "median_mmag"] == pytest.approx(0.02 * scoring.MMAG)


def test_flagged_supernovae_are_excluded(tmp_path):
    fits = tmp_path / "f"
    for name in ("11", "12", "13", "14", "15"):
        write_fit(fits, name, "g", night_of_epochs())
    table = write_windows(tmp_path / "w.csv", {
        "11": {}, "12": {"has_pipeline_window": False, "source": "unmeasured"}, "13": {"coherent_dark_light": True},
        "14": {"dark_light_flag": True, "coherent_dark_light": True}})  # fmt: skip
    with pytest.raises(ValueError, match="window table"):
        scoring.collect_fits(fits)
    kept = scoring.collect_fits(fits, windows=table)
    assert set(kept.table["SNID"]) == {"11"}
    assert kept.excluded == {"12": "no_pipeline_window", "13": "coherent_dark_light",
                             "14": "coherent_dark_light;dark_light_flag", "15": "not_in_window_table"}
    assert set(kept.summary.loc[kept.summary["excluded"] != "", "SNID"]) == {"12", "13", "14", "15"}
    assert set(scoring.collect_fits(fits, windows=table, include_flagged=True).table["SNID"]) == {
        "11", "12", "13", "14", "15"}
    old = pd.read_csv(table).drop(columns="coherent_dark_light")
    with pytest.raises(ValueError, match="lacks"):
        scoring.excluded_targets(old)


def test_cli_exclusion_in_dry_run_and_record(tmp_path):
    arguments = write_des(tmp_path)
    write_windows(tmp_path / "windows.csv", {"11": {"coherent_dark_light": True}})
    assert scoring.main(arguments + ["--dry-run", "--out", str(tmp_path / "dry")]) == 0
    with_flags = pd.read_csv(tmp_path / "dry" / "coverage_all_band.csv").set_index("band")
    without = pd.read_csv(tmp_path / "dry" / "coverage_without_exclusion_band.csv").set_index("band")
    assert with_flags.loc["g", "matched"] == 0 and with_flags.loc["g", "excluded_target"] == 1
    assert without.loc["g", "matched"] == 1
    assert json.loads((tmp_path / "dry" / "run.json").read_text())["excluded"] == {"11": "coherent_dark_light"}
    assert scoring.main(arguments + ["--dry-run", "--include-flagged", "--out", str(tmp_path / "all")]) == 0
    assert pd.read_csv(tmp_path / "all" / "coverage_all_band.csv").set_index("band").loc["g", "matched"] == 1
    without_table = arguments[: arguments.index("--windows")]
    with pytest.raises(SystemExit):
        scoring.main(without_table + ["--dry-run"])


# Options: total covariance, source noise at the night's flux, extra statistics --------------------------------


def poisson_nights(n_nights=4000, flux=100.0, per_flux=(4.0, 4.0, 6.0, 9.0), fixed=0.0, seed=7):
    """Exposures whose noise is the source's own Poisson noise (variance per unit flux ``per_flux``)."""
    rng = np.random.default_rng(seed)
    per_flux = np.asarray(per_flux)
    shape = (n_nights, len(per_flux))
    fitted = rng.poisson(flux / per_flux, shape) * per_flux + rng.normal(0, fixed, shape)
    source = np.sqrt(per_flux * np.clip(fitted, 0, None))
    return pd.DataFrame({
        "SNID": "s", "band": "g", "NIGHT": np.repeat(np.arange(n_nights), len(per_flux)), "CCDNUM": 5,
        "FLUXCAL": fitted.ravel(), "FLUXCALERR": np.hypot(source.ravel(), max(fixed, 1e-3)),
        "FLUXERR_SRC": source.ravel(), "SRC_PER_FLUX": np.tile(per_flux, n_nights),
    })  # fmt: skip


@pytest.mark.parametrize("fixed", [0.0, 5.0])
def test_common_flux_removes_the_bias_of_poisson_weights(fixed):
    table = poisson_nights(fixed=fixed)
    old = scoring.combine_nightly(table)["FLUXCAL"]
    new = scoring.combine_nightly(table, common_flux=True)["FLUXCAL"]
    standard_error = new.std() / np.sqrt(len(new))
    assert old.mean() - 100.0 < -5 * standard_error  # low fluctuations get more weight: biased faint
    assert abs(new.mean() - 100.0) < 3 * standard_error
    assert new.mean() - old.mean() > 1.0


def test_common_flux_needs_the_source_columns_and_leaves_single_epochs():
    table = poisson_nights(n_nights=1)
    bare = table.drop(columns=["FLUXERR_SRC", "SRC_PER_FLUX"])
    with pytest.raises(ValueError, match="source_terms"):
        scoring.combine_epochs(bare, common_flux=True)
    assert scoring.combine_epochs(bare.iloc[:1], common_flux=True) == scoring.combine_epochs(bare.iloc[:1])
    dark = table.assign(FLUXCAL=-1.0, FLUXCALERR=table["FLUXERR_SRC"])  # only source noise, no flux: first pass stands
    assert scoring.combine_epochs(dark, common_flux=True) == scoring.combine_epochs(dark)


def add_model_columns(directory, name, band, source, total_correlation):
    """Give a ``write_fit`` fit the source column and ``flux_cov_total`` of a fit with the error model."""
    table = pd.read_parquet(directory / f"{name}_{band}.parquet")
    table.assign(FLUXERR_SRC=source).to_parquet(directory / f"{name}_{band}.parquet", index=False)
    with np.load(directory / f"{name}_{band}_cov.npz") as f:
        saved = {key: f[key] for key in f.files}
    error = table["FLUXCALERR"].to_numpy(float)[table["IN_WINDOW"].to_numpy(bool)]
    total = total_correlation * np.outer(error, error)
    np.fill_diagonal(total, error**2)
    np.savez(directory / f"{name}_{band}_cov.npz", **saved, flux_cov_total=total)


def test_collect_fits_total_covariance_and_source_terms(tmp_path):
    epochs = night_of_epochs() + [{"mjd": 59004.2, "expnum": 3, "flux": -2.0, "err": 1.0}]
    write_fit(tmp_path / "f", "11", "g", epochs, correlation=0.1)
    write_fit(tmp_path / "f", "11", "r", night_of_epochs(), correlation=0.1)  # a fit without the error model
    add_model_columns(tmp_path / "f", "11", "g", source=[0.5, 1.0, 0.0], total_correlation=0.4)
    plain = scoring.collect_fits(tmp_path / "f", bands="g", include_flagged=True)
    assert "FLUXERR_SRC" not in plain.table and plain.covariances["11", "g"][0][0, 1] == pytest.approx(0.2)

    total = scoring.collect_fits(tmp_path / "f", include_flagged=True, total_covariance=True)
    assert total.covariances["11", "g"][0][0, 1] == pytest.approx(0.8)
    assert total.covariances["11", "r"][0][0, 1] == pytest.approx(0.2)  # falls back to flux_cov

    source = scoring.collect_fits(tmp_path / "f", bands="g", include_flagged=True, source_terms=True)
    ratio = [0.5**2 / 10.0, 1.0**2 / 20.0]
    np.testing.assert_allclose(source.table["SRC_PER_FLUX"], ratio + [np.median(ratio)])

    night = source.table.iloc[:2]
    flux, err, weighting = scoring.combine_epochs(night, total.covariances, common_flux=True)
    first = scoring.combine_epochs(night, total.covariances)[0]
    variance = night["FLUXCALERR"].to_numpy() ** 2 - night["FLUXERR_SRC"].to_numpy() ** 2
    variance = variance + night["SRC_PER_FLUX"].to_numpy() * first
    matrix = np.diag(variance)
    matrix[0, 1] = matrix[1, 0] = 0.8
    solved = np.linalg.solve(matrix, np.ones(2))
    assert weighting == "covariance"
    assert flux == pytest.approx(solved @ [10.0, 20.0] / solved.sum())
    assert err == pytest.approx(np.sqrt(1 / solved.sum()))

    keys = scoring.collect_fits(tmp_path / "f", keys_only=True, include_flagged=True, source_terms=True)
    assert "FLUXERR_SRC" not in keys.epochs


def test_flux_scale_weights_cap_and_half_count():
    snid = np.array(["a", "a", "b", "c", "d"])
    f_loo = np.array([1000.0, 1000.0, 10.0, 10.0, 10.0])
    e_pred = np.ones(5)
    weight = scoring.flux_scale_weights(snid, f_loo, e_pred, sn_cap=3.0)
    total = pd.Series(weight * f_loo**2).groupby(snid).sum()
    assert total["a"] == pytest.approx(300.0) and total["b"] == pytest.approx(100.0)
    np.testing.assert_allclose(scoring.flux_scale_weights(snid, f_loo, 2 * e_pred), 0.25)
    assert scoring.supernovae_with_half_the_weight(snid, f_loo**2) == 1
    assert scoring.supernovae_with_half_the_weight(snid, weight * f_loo**2) == 1
    assert scoring.supernovae_with_half_the_weight(snid, np.where(snid == "a", 50.0, 100.0)) == 2


def noisy_bench(n_sn=300, n_epoch=20, error=20.0, seed=11):
    """A method equal to the truth plus its own noise; the DES flux and the prediction carry their own."""
    rng = np.random.default_rng(seed)
    n = n_sn * n_epoch
    truth = 10 ** rng.uniform(np.log10(150), np.log10(600), n)
    return pd.DataFrame({
        "SNID": np.repeat([str(k) for k in range(n_sn)], n_epoch), "band": "g", "FIELD": "S1",
        "F_REF": truth + rng.normal(0, error, n), "E_REF": error,
        "F_LOO": truth + rng.normal(0, error / np.sqrt(2), n), "E_REF_PRED": error, "PRED_SNR": truth / error,
        "M": truth + rng.normal(0, error, n), "EM": error,
    })  # fmt: skip


def test_slope_against_the_prediction_has_no_noise_slope():
    bench = noisy_bench()
    keywords = {"thresholds": (10,), "bands": ("g",), "n_boot": 50}
    old = scoring.score_methods(bench, {"m": ("M", "EM")}, **keywords)[0]
    new = scoring.score_methods(bench, {"m": ("M", "EM")}, extra_stats=True, **keywords)[0]
    pd.testing.assert_frame_equal(old, new[old.columns])  # the other columns do not change
    row = new.iloc[0]
    assert row["slope"] < -5 * row["slope_err"]  # no trend in the data: F_REF is in both x and dm
    assert abs(row["slope_loo"]) < 3 * row["slope_loo_err"]
    for name in ("iv", "iv_w", "iv_cap"):
        assert abs(row[f"{name}_mmag"]) < 4 * row[f"{name}_err"]
        assert row[f"{name}_half_sne"] >= 1


def test_capped_flux_scale_resists_one_bad_bright_supernova():
    bench = noisy_bench(n_sn=100)
    bad = bench["SNID"] == "0"
    bench.loc[bad, ["F_REF", "F_LOO", "M"]] *= 30
    bench.loc[bad, "M"] *= 0.7
    bench["PRED_SNR"] = bench["F_LOO"] / bench["E_REF_PRED"]
    row = scoring.score_methods(bench, {"m": ("M", "EM")}, thresholds=(10,), bands=("g",), n_boot=50,
                                extra_stats=True)[0].iloc[0]  # fmt: skip
    assert row["iv_half_sne"] == 1 and row["iv_w_half_sne"] == 1 and row["iv_cap_half_sne"] > 10
    assert row["iv_mmag"] > 100 and row["iv_w_mmag"] > 100 and abs(row["iv_cap_mmag"]) < 30


def test_cli_options(tmp_path):
    arguments = write_des(tmp_path) + ["--i-confirm-settings-are-frozen", "v1", "--n-boot", "5"]
    fits = tmp_path / "fits"
    add_model_columns(fits, "11", "g", source=[0.5, 0.5, 0.5], total_correlation=0.5)
    add_model_columns(fits, "11", "r", source=[0.5], total_correlation=0.0)
    assert scoring.main(arguments + ["--out", str(tmp_path / "old")]) == 0
    assert scoring.main(arguments + ["--total-covariance", "--common-source-flux", "--extra-stats", "--out",
                                     str(tmp_path / "new")]) == 0  # fmt: skip
    record = json.loads((tmp_path / "new" / "run.json").read_text())
    assert record["total_covariance"] and record["common_source_flux"]
    old, new = pd.read_csv(tmp_path / "old" / "scores.csv"), pd.read_csv(tmp_path / "new" / "scores.csv")
    assert "slope_loo" not in old and {"slope_loo", "iv_w_mmag", "iv_cap_mmag", "iv_err"} <= set(new.columns)
    np.testing.assert_allclose(old["median_mmag"], new["median_mmag"])


def test_capped_flux_scale_resists_a_grossly_wrong_faint_supernova():
    """A cap on weights does not help against a flux that is wrong by most of its value; the clip does."""
    bench = noisy_bench(n_sn=100)
    bench.loc[bench["SNID"] == "0", ["F_REF", "F_LOO"]] = 3000.0
    bench.loc[bench["SNID"] == "0", "M"] = 300.0  # a tenth of the flux
    row = scoring.score_methods(bench, {"m": ("M", "EM")}, thresholds=(5,), bands=("g",), n_boot=50,
                                extra_stats=True)[0].iloc[0]  # fmt: skip
    assert row["iv_w_mmag"] > 100 and abs(row["iv_cap_mmag"]) < 30


def test_exclude_moving_stars_and_psf_chromatic(tmp_path):
    assert "des-5yr-harmonized-20261219" in str(scoring.DEFAULT_BENCHMARK)
    fits = tmp_path / "fits"
    # SN 11 has one high-S/N blue pair (g-i = 0.0 -> clamped_blue), one low-S/N g epoch (MJD 59020),
    # and one isolated r epoch far from g/i (MJD 59050 -> no_colour).
    epochs_g = [{"mjd": 59000.2, "expnum": 1, "flux": 100.0, "err": 2.0},
                {"mjd": 59020.2, "expnum": 3, "flux": 4.0, "err": 2.0}]
    epochs_i = [{"mjd": 59000.21, "expnum": 2, "flux": 100.0, "err": 2.0},
                {"mjd": 59020.21, "expnum": 4, "flux": 100.0, "err": 2.0}]
    epochs_r = [{"mjd": 59050.2, "expnum": 5, "flux": 50.0, "err": 2.0}]
    for sn in ("10", "11"):
        write_fit(fits, sn, "g", epochs_g)
        write_fit(fits, sn, "i", epochs_i)
        write_fit(fits, sn, "r", epochs_r)
        for band in ("g", "i", "r"):
            p = fits / f"{sn}_{band}.parquet"
            df = pd.read_parquet(p).assign(AIRMASS=1.4, FWHM=4.2)
            df.to_parquet(p, index=False)
    win = pd.DataFrame([
        {"name": "10", "kind": "sn", "mjd_start": 58900.0, "mjd_end": 59100.0, "source": "pipeline",
         "has_pipeline_window": True, "coherent_dark_light": False, "dark_light_flag": False, "mstar_pm_flag": True},
        {"name": "11", "kind": "sn", "mjd_start": 58900.0, "mjd_end": 59100.0, "source": "pipeline",
         "has_pipeline_window": True, "coherent_dark_light": False, "dark_light_flag": False, "mstar_pm_flag": False},
    ])
    raw = scoring.collect_fits(fits, windows=win)
    assert set(raw.table["SNID"]) == {"10", "11"} and raw.chrom_stats is None
    filt = scoring.collect_fits(fits, windows=win, exclude_moving_stars=True, psf_chromatic=True)
    assert set(filt.table["SNID"]) == {"11"} and filt.excluded == {"10": "mstar_pm_flag"}
    st = filt.chrom_stats
    assert st["n_chrom_total"] == 5
    assert st["n_chrom_corrected"] == 2 and st["n_chrom_clamped_blue"] == 2 and st["n_chrom_unclamped"] == 0
    assert st["n_chrom_low_snr"] == 2 and st["n_chrom_no_colour"] == 1 and st["n_chrom_bad_input"] == 0
    # Blue g-i = 0.0 source at airmass 1.4 in g gets brightened (> 100.0), while low-S/N & no-colour stay untouched.
    g_rows = filt.table.loc[filt.table["band"] == "g"].sort_values("MJD")
    assert float(g_rows.iloc[0]["FLUXCAL"]) > 100.2
    assert float(g_rows.iloc[1]["FLUXCAL"]) == pytest.approx(4.0)
    assert float(filt.table.loc[filt.table["band"] == "r", "FLUXCAL"].iloc[0]) == pytest.approx(50.0)
    # Symmetric SFFT helper applies the exact same clamped correction.
    sfft_df = filt.table[["SNID", "band", "MJD", "FLUXCAL", "FLUXCALERR"]].copy()
    sfft_df["FLUXCAL"] = [100.0, 4.0, 100.0, 100.0, 50.0]
    sfft_df["FLUXCALERR"] = 2.0
    sfft_df = sfft_df.assign(AIRMASS=1.4, FWHM=4.2)
    sfft_corr, sfft_st = scoring._apply_table_psf_chromatic(sfft_df)
    assert sfft_st == st
    assert float(sfft_corr.loc[sfft_corr["band"] == "g"].sort_values("MJD").iloc[0]["FLUXCAL"]) == pytest.approx(
        float(g_rows.iloc[0]["FLUXCAL"])
    )
