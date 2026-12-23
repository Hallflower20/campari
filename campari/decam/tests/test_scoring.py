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
