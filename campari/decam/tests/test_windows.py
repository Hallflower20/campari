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
    return {"light_windows": tmp_path / "windows.parquet", "measured": tmp_path / "sample.csv",
            "association": tmp_path / "association.parquet"}


TARGETS = pd.DataFrame({"name": ["101", "102", "103", "104", "S1", "B1"],
                        "kind": ["sn", "sn", "sn", "sn", "star", "blank"]})


def test_sources_and_envelopes(products):
    table = windows.make_windows(TARGETS, **products).set_index("name")
    assert list(table["source"]) == ["pipeline", "undetected", "pipeline", "unmeasured", "star", "blank"]
    assert tuple(table.loc["101", ["mjd_start", "mjd_end"]]) == (56940.5, 58210.5)
    assert table.loc["101", "intervals"] == "56940.5:57410.5;57940.5:58210.5"
    assert tuple(table.loc["103", ["mjd_start", "mjd_end"]]) == (56540.5, 56810.5)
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
    assert table.loc["101", "intervals"] == "56940.5:57410.5;57940.5:58210.5"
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
