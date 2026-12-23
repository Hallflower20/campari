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


def test_load_benchmark_keeps_cosmology_list(tmp_path):
    frame = pd.DataFrame({column: [1.0, 1.0] for column in scoring.BENCHMARK_COLUMNS})
    frame["DES_SNID"] = ["11", "12"]
    frame.to_parquet(tmp_path / "rows.parquet")
    (tmp_path / "cids.csv").write_text("CID,IDSURVEY\n11,10\n12,5\n")
    bench = scoring.load_benchmark(tmp_path / "rows.parquet", tmp_path / "cids.csv")
    assert bench["SNID"].tolist() == ["11"]
    assert {"F_REF", "F_SFFT", "E_REF_PRED", "NIGHT"} <= set(bench.columns)
