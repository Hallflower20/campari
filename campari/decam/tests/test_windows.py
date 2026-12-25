"""Free-flux windows. Uses small made-up tables, never the pipeline's products."""

import numpy as np
import pandas as pd
import pytest
from decam_cosmology.blinding import BlindnessViolationError
from decam_cosmology.photometry.baseline import find_light_windows

from campari.decam import windows


@pytest.fixture
def products(tmp_path):
    """Pipeline-like tables. BOX1 has light around 57000 (listed by two batches), 57200 (within the padding) and 58000,
    BOX2 has none, BOX3 has one window."""
    light = pd.DataFrame({"SNID": ["BOX1", "BOX1", "BOX1", "BOX1", "BOX3"],
                          "first": [58000.0, 57000.0, 57000.0, 57200.0, 56600.0],
                          "last": [58010.0, 57050.0, 57050.0, 57210.0, 56610.0]})
    light["lo"], light["hi"] = light["first"] + 0.5 - 60, light["last"] + 0.5 + 200
    light.to_parquet(tmp_path / "windows.parquet")
    pd.DataFrame({"SNID": ["BOX1", "BOX2", "BOX3"]}).to_csv(tmp_path / "sample.csv", index=False)
    pd.DataFrame({"REQ": ["BOX1", "BOX2", "BOX3", "BOX4"], "SNID": ["101", "102", "103", "104"]}).to_parquet(
        tmp_path / "association.parquet")
    # Noise of zero mean in the season of 56500 (dark for every object).
    points_table([("BOX1", 56500.0, 0.0), ("BOX3", 56480.0, 0.0)]).to_parquet(tmp_path / "points.parquet")
    return {"light_windows": tmp_path / "windows.parquet", "measured": tmp_path / "sample.csv",
            "association": tmp_path / "association.parquet", "points": tmp_path / "points.parquet"}


def points_table(seasons, n=20, batch="a"):
    """Pipeline-like measurements: for each (box, first MJD, flux in units of the error) n nights in g and r, the
    flux alternating by one error about that level."""
    rows = []
    for box, start, level in seasons:
        for band in "gr":
            for k in range(n):
                rows.append({"SNID": box, "BATCH": batch, "band": band, "MJD": start + k, "HAS_BASELINE": True,
                             "FLUX_OURS_BASESUB": 10.0 * (level + (-1) ** k), "E_OURS": 10.0,
                             "BASELINE_OURS_ERR": 0.0})
    return pd.DataFrame(rows)


TARGETS = pd.DataFrame({"name": ["101", "102", "103", "104", "S1", "B1"],
                        "kind": ["sn", "sn", "sn", "sn", "star", "blank"]})


def test_sources_and_envelopes(products):
    table = windows.make_windows(TARGETS, **products).set_index("name")
    assert list(table["source"]) == ["pipeline", "undetected", "pipeline", "unmeasured", "star", "blank"]
    assert tuple(table.loc["101", ["mjd_start", "mjd_end"]]) == (56940.5, 58310.5)
    assert table.loc["101", "intervals"] == "56940.5:57510.5;57940.5:58310.5"
    assert tuple(table.loc["103", ["mjd_start", "mjd_end"]]) == (56540.5, 56910.5)
    assert list(table["has_pipeline_window"]) == [True, False, True, False, False, False]
    assert not table["dark_light_flag"].any() and not table["n_lit_seasons_freed"].any()
    assert not table["coherent_dark_light"].any() and not table["coherent_dark_dip"].any()
    assert set(table["window_rule"]) == {
        "pad60/300; nothing freed; flags: season S>=3 or 3 nights within 30 d beyond S/N 5"}
    assert table.loc["S1", "mjd_start"] == 0 and table.loc["S1", "mjd_end"] > 60000
    for name in ("102", "104", "B1"):
        assert tuple(table.loc[name, ["mjd_start", "mjd_end"]]) == windows.pseudo_season(name)


def test_names_without_association(products):
    targets = pd.DataFrame({"name": ["BOX1", "BOX2"], "kind": "sn"})
    table = windows.make_windows(targets, **products | {"association": None})
    assert list(table["source"]) == ["pipeline", "undetected"]


def test_incomplete_association_is_an_error(products, tmp_path):
    pd.DataFrame({"REQ": ["BOX1"], "SNID": ["101"]}).to_parquet(tmp_path / "short.parquet")
    with pytest.raises(ValueError, match="missing from"):
        windows.make_windows(TARGETS, **products | {"association": tmp_path / "short.parquet"})


def test_pseudo_season():
    drawn = [windows.pseudo_season(f"B{k}") for k in range(500)]
    assert drawn == [windows.pseudo_season(f"B{k}") for k in range(500)]
    starts, counts = np.unique([start for start, _ in drawn], return_counts=True)
    assert len(starts) == 5 and counts.min() > 70
    assert all(364 < end - start < 367 for start, end in drawn)
    assert windows.pseudo_season("B1", seasons=[2020])[0] == 59031.0  # 1 July 2020
    # The order of the season list does not matter, the seed does.
    assert windows.pseudo_season("B1", seasons=(2017, 2013, 2015)) == windows.pseudo_season("B1", (2013, 2015, 2017))
    assert any(windows.pseudo_season(f"B{k}", seed=1) != drawn[k] for k in range(10))


def test_matches_the_package_rule_on_light_curves():
    """The envelope of find_light_windows brackets a simulated transient with the documented padding."""
    rng = np.random.default_rng(0)
    mjd = np.sort(np.concatenate([rng.uniform(56530, 56700, 60), rng.uniform(56900, 57060, 60)]))
    flux = rng.normal(0, 1, 120) + 30 * ((mjd > 56950) & (mjd < 57000))
    rows = pd.DataFrame({"SNID": "BOX1", "pos_src": "own", "band": "r", "scope": "a", "det": "N4", "MJD": mjd,
                         "F_OURS": flux, "E_OURS": 1.0})
    light, _, _ = find_light_windows(rows)
    lit = mjd[(mjd > 56950) & (mjd < 57000)]
    # The rule also combines epochs within 15 days, which can flag nights up to that far outside the light.
    assert -76 <= light["lo"].min() - lit.min() <= -59
    assert 199 <= light["hi"].max() - lit.max() <= 216


def test_blinded_columns_are_refused(tmp_path):
    pd.DataFrame({"SNID": ["1"], "PEAKMJD": [1.0]}).to_csv(tmp_path / "x.csv", index=False)
    with pytest.raises(BlindnessViolationError):
        windows._read(tmp_path / "x.csv", ["SNID", "PEAKMJD"])


@pytest.mark.parametrize("suffix", [".csv", ".parquet"])
def test_command_line(products, tmp_path, suffix):
    TARGETS.assign(ra=1.0).to_csv(tmp_path / "targets.csv", index=False)
    out = tmp_path / f"out{suffix}"
    windows.main(["--targets", str(tmp_path / "targets.csv"), "--out", str(out),
                  *(f"--{k.replace('_', '-')}={v}" for k, v in products.items())])
    pd.testing.assert_frame_equal(windows.read_windows(out), windows.make_windows(TARGETS, **products))


def test_bad_input(products, tmp_path):
    with pytest.raises(ValueError, match="Duplicate"):
        windows.make_windows(pd.concat([TARGETS, TARGETS]), **products)
    with pytest.raises(ValueError, match="Unknown target kinds"):
        windows.make_windows(pd.DataFrame({"name": ["1"], "kind": ["qso"]}), **products)
    pd.DataFrame({"name": ["1"], "mjd_start": [5.0], "mjd_end": [5.0], "source": ["x"]}).to_csv(tmp_path / "w.csv")
    with pytest.raises(ValueError, match="empty"):
        windows.read_windows(tmp_path / "w.csv")


def test_reading_several_tables(products, tmp_path):
    real = windows.make_windows(TARGETS, **products)
    real.to_csv(tmp_path / "real.csv", index=False)
    # As written by the fake plan: no kind and no intervals.
    fake = pd.DataFrame({"name": ["F1", "F2"], "mjd_start": [1.5, 2.0], "mjd_end": [10.0, 20.25], "source": "fake"})
    fake.to_csv(tmp_path / "fake.csv", index=False)
    table = windows.read_windows([tmp_path / "real.csv", tmp_path / "fake.csv"]).set_index("name")
    assert len(table) == 8
    assert table.loc["F2", "kind"] == "fake" and table.loc["F2", "intervals"] == "2.0:20.25"
    assert table.loc["101", "intervals"] == "56940.5:57510.5;57940.5:58310.5"
    pd.testing.assert_frame_equal(windows.read_windows(real), real)

    clash = fake.assign(name=["F3", "101"])
    with pytest.raises(ValueError, match="e.g. 101 in .*real.csv and windows table 2"):
        windows.read_windows([tmp_path / "real.csv", clash])


@pytest.mark.parametrize("text", ["1.0:5.0", "0.0:4.0;3.0:9.0", "5.0:9.0;0.0:4.0", "0.0:9.0:1.0"])
def test_inconsistent_intervals_are_refused(text):
    table = pd.DataFrame({"name": ["1"], "mjd_start": [0.0], "mjd_end": [9.0], "source": ["x"], "intervals": [text]})
    with pytest.raises(ValueError, match="intervals"):
        windows.read_windows(table)


def test_interval_helpers():
    pairs = [(1.0, 2.5), (57000.123456789, 57001.0)]
    assert windows.parse_intervals(windows.format_intervals(pairs)) == pairs
    np.testing.assert_array_equal(windows.in_intervals([0.9, 1.0, 2.5, 3.0, 57000.5], pairs), [0, 1, 1, 0, 1])
    assert windows.merge_intervals([5, 0, 3], [6, 3, 4]) == [(0.0, 4.0), (5.0, 6.0)]


def test_padding_is_a_parameter(products):
    table = windows.make_windows(TARGETS, pad_before=60, pad_after=200, **products).set_index("name")
    assert table.loc["101", "intervals"] == "56940.5:57410.5;57940.5:58210.5"  # the pipeline's own windows
    table = windows.make_windows(TARGETS, pad_before=100, pad_after=200, **products).set_index("name")
    assert table.loc["103", "mjd_start"] == 56500.5
    assert table["window_rule"].str.startswith("pad100/200; nothing freed;").all()


def season_s(level, n=20):
    """S of one season of points_table: two bands of n nights, scatter of one error about `level` errors."""
    chi2 = max(n / (n - 1), 1.0)
    return np.sqrt(2) * level * np.sqrt(n / chi2)


@pytest.mark.parametrize("level, freed, flagged", [(2.0, True, False), (0.65, False, True), (0.3, False, False),
                                                   (-2.0, False, False)])
def test_lit_seasons(products, level, freed, flagged):
    """A season's S is about 6.16 * level: level 2 is freed (S 12), 0.65 only flagged (S 4), 0.3 neither."""
    start = 56500.0  # the season of 1 July 2013, before the window of 103
    points_table([("BOX3", start, level)]).to_parquet(products["points"])
    default = windows.make_windows(TARGETS, **products).set_index("name").loc["103"]
    assert default["intervals"] == "56540.5:56910.5" and default["n_lit_seasons_freed"] == 0  # nothing freed
    assert default["dark_light_flag"] == (freed or flagged)
    table = windows.make_windows(TARGETS, free_threshold=5, **products).set_index("name")
    row = table.loc["103"]
    assert row["window_rule"].startswith("pad60/300; seasons freed at S>=5;")
    assert row["n_lit_seasons_freed"] == int(freed)
    assert row["dark_light_flag"] == flagged
    if freed:
        # the whole season 2013-07-01 to 2014-06-30 is free, and no other season is left to measure
        assert row["intervals"].startswith("56474.0:") and np.isnan(row["dark_light_S_max"])
    else:
        assert row["intervals"] == "56540.5:56910.5"
        assert row["dark_light_S_max"] == pytest.approx(season_s(level))


def test_season_light_ignores_window_epochs_and_adds_baseline_error(products):
    points = points_table([("BOX3", 56500.0, 2.0)])
    assert windows.season_light(points, [(56474.0, 56600.0)]) == []
    (start, end, s), = windows.season_light(points, [(57000.0, 57100.0)])
    assert (start, round(end)) == (56474.0, 56839) and s == pytest.approx(season_s(2.0))
    shared = points.assign(BASELINE_OURS_ERR=10.0)  # an error of one epoch that does not average down
    assert windows.season_light(shared, [(57000.0, 57100.0)])[0][2] < 0.3 * s


def test_object_without_a_window_is_flagged_but_not_changed(products):
    points_table([("BOX2", 56500.0, 3.0)]).to_parquet(products["points"])
    table = windows.make_windows(pd.DataFrame({"name": ["102"], "kind": "sn"}), seasons=[2016], **products)
    row = table.iloc[0]
    assert row["source"] == "undetected" and not row["has_pipeline_window"]
    assert (row["mjd_start"], row["mjd_end"]) == windows.pseudo_season("102", seasons=[2016])
    assert row["n_lit_seasons_freed"] == 0 and row["dark_light_flag"]


def test_points_without_baseline_are_not_used(products):
    points_table([("BOX3", 56500.0, 3.0)]).assign(HAS_BASELINE=False).to_parquet(products["points"])
    table = windows.make_windows(TARGETS, **products).set_index("name")
    assert np.isnan(table.loc["103", "dark_light_S_max"]) and table.loc["103", "n_lit_seasons_freed"] == 0


def bright_nights(sign, nights):
    """g and r measurements of BOX3, zero except ``sign`` * 8 errors on the given MJDs."""
    points = points_table([("BOX3", 56500.0, 0.0)], n=60)
    points["FLUX_OURS_BASESUB"] = np.where(points["MJD"].isin(nights), sign * 80.0, points["FLUX_OURS_BASESUB"] * 0.1)
    return points


def test_clustered_nights():
    assert windows.clustered_nights([1, 10, 31]).tolist() == [1, 10, 31]
    assert windows.clustered_nights([1, 10, 32]).tolist() == []
    assert windows.clustered_nights([1, 2, 3, 100, 101]).tolist() == [1, 2, 3]


@pytest.mark.parametrize("sign, name, other", [(1, "light", "dip"), (-1, "dip", "light")])
def test_coherent_dark_light_and_dip(products, sign, name, other):
    bright_nights(sign, [56502.0, 56510.0, 56529.0, 56555.0]).to_parquet(products["points"])
    row = windows.make_windows(TARGETS, **products).set_index("name").loc["103"]
    assert row[f"coherent_dark_{name}"] and not row[f"coherent_dark_{other}"]
    assert row[f"n_coherent_{name}_nights"] == 3 and row[f"coherent_{name}_range"] == "2013-07-28..2013-08-24"
    assert row[f"coherent_{other}_range"] == "-"
    assert row["intervals"] == "56540.5:56910.5"  # no window is altered
    row = windows.make_windows(TARGETS, coherent_nights=4, **products).set_index("name").loc["103"]
    assert not row[f"coherent_dark_{name}"]


def test_coherent_light_ignores_window_epochs(products):
    points = bright_nights(1, [56502.0, 56510.0, 56529.0])
    assert windows.dark_light(points, [(56500.0, 56520.0)])["coherent_dark_light"] is False
    assert windows.dark_light(None, [(56500.0, 56520.0)])["coherent_light_range"] == "-"


def test_deterministic_default_paths():
    assert "des-5yr-harmonized-20261219" in str(windows.DEFAULT_LIGHT_WINDOWS)


def test_gaia_pm_attachment(products, monkeypatch):
    import decam_cosmology.calibration.moving_stars as ms

    def fake_query(df, **kwargs):
        n = len(df)
        flag = np.arange(n) == 0
        return pd.DataFrame({
            "MSTAR_PM_FLAG": flag,
            "MSTAR_PM_SEP_ARCSEC": np.where(flag, 0.95, np.nan),
            "MSTAR_PM_MASYR": np.where(flag, 82.4, np.nan),
            "MSTAR_PM_GMAG": np.where(flag, 19.5, np.nan),
        })

    monkeypatch.setattr(ms, "query_gaia_pm_targets", fake_query)
    with pytest.raises(ValueError, match="ra"):
        windows.make_windows(TARGETS, **products, gaia_pm=True)
    with_coords = TARGETS.assign(ra=52.5, dec=-28.1)
    out = windows.make_windows(with_coords, **products, gaia_pm=True)
    assert out["mstar_pm_flag"].tolist() == [True, False, False, False, False, False]
    assert out.loc[0, "mstar_pm_sep_arcsec"] == pytest.approx(0.95)
