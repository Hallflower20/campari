import numpy as np
import pandas as pd
import pytest
from astropy.io import fits

from campari.decam import targets as tg


def ccd_header(ra=42.6, dec=-0.25, nx=2046, ny=4094):
    """DECam-like TPV header: x along declination, y along right ascension."""
    h = fits.Header()
    h["NAXIS"], h["NAXIS1"], h["NAXIS2"] = 2, nx, ny
    h["CTYPE1"], h["CTYPE2"] = "RA---TPV", "DEC--TPV"
    h["CUNIT1"], h["CUNIT2"] = "deg", "deg"
    h["CRVAL1"], h["CRVAL2"] = ra, dec
    h["CRPIX1"], h["CRPIX2"] = nx / 2, ny / 2
    h["CD1_1"], h["CD1_2"] = 0.0, 7.286e-5
    h["CD2_1"], h["CD2_2"] = -7.286e-5, 0.0
    h["PV1_1"], h["PV2_1"], h["PV1_7"], h["PV2_7"] = 1.0, 1.0, -0.004, -0.007
    return h


def target_table(ra, dec, kind="sn"):
    return pd.DataFrame({"name": [f"{i:05d}" for i in range(len(ra))], "ra": ra, "dec": dec, "kind": kind,
                         "field": "S1"})


def test_target_list_round_trip(tmp_path):
    table = target_table([42.123456789, 0.5], [-0.25, -89.0])
    tg.write_targets(tmp_path / "t.csv", table)
    back = tg.read_targets(tmp_path / "t.csv")
    assert list(back["name"]) == ["00000", "00001"]
    np.testing.assert_allclose(back["ra"], table["ra"], atol=1e-10)


@pytest.mark.parametrize("change", [{"name": ["a", "a"]}, {"kind": ["sn", "galaxy"]}, {"ra": [np.nan, 1.0]},
                                    {"name": ["x" * 33, "b"]}])
def test_bad_target_lists_are_refused(change):
    table = target_table([1.0, 2.0], [0.0, 0.0]).assign(**change)
    with pytest.raises(ValueError):
        tg._check_targets(table)


def test_targets_on_ccd_positions_and_edges():
    header = ccd_header()
    wcs = tg.as_wcs(header)
    x = np.array([0.0, 1000.3, 2045.4, 2055.0, -8.0, 1000.0])
    y = np.array([0.0, 2000.7, 4093.4, 100.0, 50.0, 4110.0])
    ra, dec = wcs.all_pix2world(x, y, 0)
    # The last two rows are far from the CCD, one of them on the opposite side of the sky.
    table = target_table(np.append(ra, [43.5, 222.6]), np.append(dec, [-0.25, 0.25]))
    on = tg.targets_on_ccd(header, (4094, 2046), table)
    assert list(on.index) == [0, 1, 2]
    np.testing.assert_allclose(on["x"], x[:3], atol=1e-4)
    np.testing.assert_allclose(on["y"], y[:3], atol=1e-4)
    assert list(tg.targets_on_ccd(header, (4094, 2046), table, margin_px=10).index) == [0, 1, 2, 3, 4]
    assert list(tg.targets_on_ccd(header, (4094, 2046), table, margin_px=-20).index) == [1]


def test_resolver(tmp_path):
    for name in ("im1", "dq1", "im3"):
        (tmp_path / name).write_text("x")
    inv = pd.DataFrame({"expnum": [1, 2, 3], "band": "r", "caldat": "2015-08-14", "propid": "2012B-0001",
                        "field": "S1", "image_path": [str(tmp_path / "im1"), str(tmp_path / "im2"),
                                                      str(tmp_path / "im3")],
                        "dq_path": [str(tmp_path / "dq1"), str(tmp_path / "dq2"), ""]})
    table, missing = tg.resolve_exposures([3, 1, 2, 9, 1], inventory=inv)
    assert list(table["expnum"]) == [1]
    assert set(missing) == {2, 3, 9}
    assert "absent" in missing[2]
    tg.write_exposures(tmp_path / "e.csv", table)
    pd.testing.assert_frame_equal(tg.read_exposures(tmp_path / "e.csv"), table)


def test_exposure_list_may_carry_extra_columns(tmp_path):
    row = {"expnum": 1, "band": "r", "caldat": "2015-08-14", "propid": "p", "field": "S1", "image_path": "i",
           "dq_path": "d", "exptime": 150.0, "default_use": True}
    pd.DataFrame([row]).to_csv(tmp_path / "e.csv", index=False)
    assert list(tg.read_exposures(tmp_path / "e.csv")["expnum"]) == [1]


def test_field_names():
    assert tg.field_from_object("DES supernova hex SN-S1 tiling 20") == "S1"
    assert tg.field_from_object("C26202/HST") == ""
    centres = tg.des_field_centres()
    assert len(centres) == 10
    ra, dec = np.array(list(centres.values())).T
    assert list(tg.nearest_des_field(ra, dec)) == list(centres)


def test_des_candidates_read_only_identifiers_and_coordinates(monkeypatch):
    from decam_cosmology import blinding

    asked = []

    def reader(path, columns, **kwargs):
        asked.extend(columns)
        return pd.DataFrame({"SNID": ["1282454"], "RA": [42.784302], "DEC": [-0.240508]})

    monkeypatch.setattr(blinding, "read_whitelisted_fits_columns", reader)
    table = tg.load_des_candidates("unused")
    assert set(asked) == {"SNID", "RA", "DEC"}
    assert table.loc[0, "field"] == "S1" and table.loc[0, "kind"] == "sn"
